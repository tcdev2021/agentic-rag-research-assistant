from src.agent.graph import ResearchAgent
from src.agent.requirements import REVIEW, sections
from src.agent.routing import resolve_follow_up
from tests.conftest import FakeProvider, doc_id


def test_review_retries_omissions_and_excludes_other_documents(corpus):
    def complete(payload):
        assert payload["previous_questions"] == []
        assert payload["required_heading"] == REVIEW
        assert all("Study B" in e["source"] for e in payload["EVIDENCE"])
        return {"claims": [{"heading": h, "text": "Consider a patient-level split.",
                            "kind": "critique", "evidence_ids": ["E1"]} for h in REVIEW]}

    provider = FakeProvider([{"claims": []}, complete])
    state = ResearchAgent(corpus, provider).run(
        "Act as a peer reviewer. Critique Teaching Study B and list major weaknesses.",
        list(corpus.documents), [{"role": "user", "content": "Summarize Study C"}])
    assert state["selected_ids"] == [doc_id(corpus, "image_split")]
    assert len(state["answer"].claims) == 5
    assert state["model_calls"] == 2


def test_followup_does_not_switch_models(corpus):
    history = [{"role": "user", "content": "What was DenseNet-121 external accuracy?"}]
    state = ResearchAgent(corpus, None).run(
        "Why is its performance less reliable and how could we improve it?",
        list(corpus.documents), history)
    assert state["selected_ids"] == [doc_id(corpus, "patient_split")]
    assert all("Study C" not in note for note in state["answer"].caveats)


def test_gaps_have_four_parts_and_do_not_inherit_previous_task():
    question = "Identify three research gaps across all three studies and their contributions."
    assert resolve_follow_up(question, [{"role": "user", "content": "Review Study B"}]) == question
    assert len(sections(question, ["identify_research_gaps"])) == 12


def test_incomplete_review_is_flagged_after_retry(corpus):
    partial = {"claims": [{"heading": "Strengths", "kind": "critique",
                           "text": "Clear reporting.", "evidence_ids": ["E1"]}]}
    state = ResearchAgent(corpus, FakeProvider([partial, partial])).run(
        "Critique Study B", list(corpus.documents))
    assert state["answer"].outcome == "partial"
    assert any("Publication recommendation" in note for note in state["answer"].caveats)
