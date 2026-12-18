import dataclasses

from src.agent.graph import ResearchAgent
from src.agent.routing import direct_route, resolve_follow_up
from src.agent.tools import TOOL_NAMES, build_tools, validate_call
from src.discovery.records import Record
from src.models.provider import ProviderError
from src.quota import QuotaExceeded
from tests.conftest import FakeProvider, doc_id

QUESTION = "What was the test AUC of the DenseNet-121?"
QUOTE = "The DenseNet-121 achieved a test AUC of 0.89"


def answer_with(text, quote=QUOTE, needle=QUOTE):
    def reply(payload):
        item = next(e for e in payload["EVIDENCE"] if needle in " ".join(e["text"].split()))
        return {"claims": [{"text": text, "evidence_ids": [item["id"]], "quote": quote}]}
    return reply


def test_routing_choices():
    assert direct_route(QUESTION, 3) == "search_documents"
    assert direct_route("Summarize this paper", 1) == "summarize_paper"
    assert direct_route("Find related papers on pneumonia", 1) == "search_academic_papers"
    assert direct_route("Summarize and compare these", 2) is None
    assert direct_route("Analyze these papers", 2) is None


def test_tools_have_schemas_and_reject_bad_calls(corpus):
    ids = list(corpus.documents)
    tools = build_tools(corpus, ids)
    assert {t.name for t in tools} == set(TOOL_NAMES)
    assert next(t for t in tools if t.name == "search_documents").invoke({"query": "Dice"})
    for name, args in [("delete_files", {}), ("search_documents", {"query": "x", "path": "/"}),
                       ("summarize_paper", {"doc_ids": ["other-session"]}),
                       ("compare_papers", {"doc_ids": [ids[0]]})]:
        try:
            validate_call(name, args, ids)
        except ValueError:
            continue
        raise AssertionError(name)


def test_simple_question_uses_one_call(corpus):
    provider = FakeProvider([answer_with("The DenseNet-121 achieved a test AUC of 0.89.")])
    state = ResearchAgent(corpus, provider).run(QUESTION, list(corpus.documents))
    assert state["answer"].outcome == "answered" and state["model_calls"] == 1
    claim = state["answer"].claims[0]
    assert claim.status == "supported" and claim.citations[0].page == 2
    assert [e["step"] for e in state["events"]][-3:] == ["Generate", "Verify citations", "Finish"]


def test_paraphrase_needs_second_check(corpus):
    provider = FakeProvider([
        answer_with("Discrimination on testing, measured by AUC, was 0.89 for DenseNet-121."),
        {"verdicts": [{"index": 0, "verdict": "unsupported"}]},
    ])
    state = ResearchAgent(corpus, provider).run(QUESTION, list(corpus.documents))
    assert state["model_calls"] == 2 and state["answer"].outcome == "abstained"
    assert state["answer"].suppressed[0].status == "insufficient"


def test_model_selects_tools_and_invalid_ones_are_rejected(corpus):
    ids = list(corpus.documents)
    provider = FakeProvider(tool_calls=[
        {"name": "run_shell", "args": {"cmd": "ls"}},
        {"name": "analyze_methodology", "args": {"doc_ids": ids[:1]}},
    ])
    state = ResearchAgent(corpus, provider).run("Analyze these papers", ids)
    assert state["tools_run"] == ["analyze_methodology"]
    assert any("Rejected tool call" in e for e in state["errors"])
    assert state["model_calls"] <= 4


def test_retry_terminates_and_abstains_without_a_call(corpus):
    provider = FakeProvider()
    state = ResearchAgent(corpus, provider).run(
        "What is the zygomatic kryptonite dosage?", list(corpus.documents))
    assert state["retries"] == 1 and state["answer"].outcome == "abstained"
    assert state["model_calls"] == 0
    assert sum(e["step"].startswith("Tool:") for e in state["events"]) == 2


def test_invalid_output_is_repaired_once_and_calls_are_capped(corpus):
    provider = FakeProvider(["not json"] * 9)
    state = ResearchAgent(corpus, provider).run(QUESTION, list(corpus.documents))
    assert state["model_calls"] == 2 and state["answer"].outcome == "evidence_only"
    tight = dataclasses.replace(corpus.settings, max_model_calls=1)
    corpus.settings = tight
    state = ResearchAgent(corpus, FakeProvider(["not json"] * 9)).run(
        QUESTION, list(corpus.documents))
    assert state["model_calls"] == 1


def test_provider_and_quota_errors_keep_evidence(corpus):
    ids = list(corpus.documents)
    provider = FakeProvider([ProviderError("quota", "The model provider's limit was reached.")])
    answer = ResearchAgent(corpus, provider).run(QUESTION, ids)["answer"]
    assert answer.outcome == "evidence_only" and answer.passages and "limit" in answer.message

    def no_quota():
        raise QuotaExceeded("This session has used its 30 model requests.")

    provider = FakeProvider()
    answer = ResearchAgent(corpus, provider, charge=no_quota).run(QUESTION, ids)["answer"]
    assert answer.outcome == "evidence_only" and provider.prompts == []


def test_missing_key_never_simulates_an_answer(corpus):
    answer = ResearchAgent(corpus, None).run(QUESTION, list(corpus.documents))["answer"]
    assert answer.outcome == "evidence_only" and answer.claims == []


def test_follow_up_uses_history_and_retrieves_again(corpus):
    history = [{"role": "user", "content": "What Dice score did the 3D U-Net reach?"}]
    assert "Dice" in resolve_follow_up("And what about its baseline?", history)
    state = ResearchAgent(corpus, None).run(
        "And what about its baseline?", list(corpus.documents), history)
    assert any(e.doc_id == doc_id(corpus, "mri") for e in state["evidence"])


def test_external_search_is_only_proposed(corpus):
    state = ResearchAgent(corpus, None).run(
        "Find related papers on chest radiographs", list(corpus.documents))
    assert state["answer"].outcome == "external_proposal"
    assert state["answer"].proposal["type"] == "search"


def test_input_limits(corpus):
    agent = ResearchAgent(corpus, None)
    assert agent.run("x" * 2001, list(corpus.documents))["answer"].outcome == "error"
    assert agent.run("Hello there", [])["answer"].outcome == "error"
    assert agent.run("Compare them", list(corpus.documents)[:1], task="compare_papers")[
        "answer"].outcome == "error"


def test_summary_reports_coverage_within_budget(corpus):
    state = ResearchAgent(corpus, None).run(
        "Summarize", list(corpus.documents), task="summarize_paper")
    assert sum(corpus.count_tokens(e.text) for e in state["evidence"]) <= 3200
    assert len({e.doc_id for e in state["evidence"]}) == 3
    assert any("not the full text" in c for c in state["answer"].caveats)


def test_selected_discovery_record_is_used_at_its_evidence_level(corpus):
    record = Record(title="Chest radiograph triage", year=2024, source="OpenAlex",
                    abstract="We study triage of chest radiographs.").as_evidence()
    state = ResearchAgent(corpus, None).run(
        "Write a literature review", [], task="generate_literature_review", records=[record])
    assert [e.level for e in state["evidence"]] == ["abstract only"]


def test_progress_callback_reports_each_step_and_matches_a_plain_run(corpus):
    question = "What was the test AUC of the DenseNet-121?"
    seen: list[int] = []
    streamed = ResearchAgent(corpus, None).run(
        question, list(corpus.documents), on_event=lambda events: seen.append(len(events)))
    plain = ResearchAgent(corpus, None).run(question, list(corpus.documents))
    assert seen == sorted(seen) and seen[-1] == len(streamed["events"]) >= 3
    assert len(set(seen)) > 1
    assert streamed["answer"].outcome == plain["answer"].outcome
    assert [e["step"] for e in streamed["events"]] == [e["step"] for e in plain["events"]]
