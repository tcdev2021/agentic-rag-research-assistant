"""Failures found in review, kept so they do not come back."""

import dataclasses

import pytest

from src.agent.evidence import verify_claim
from src.agent.graph import ResearchAgent
from src.agent.routing import direct_route
from src.agent.tools import to_evidence
from src.models.schemas import DraftClaim, Evidence
from src.retrieval.index import Corpus, Hit
from tests.conftest import BODY, FakeEmbedder, FakeProvider, make_pdf

SECTIONS = [("Introduction", "objective"), ("Methods", "model architecture"),
            ("Data", "dataset split"), ("Results", "performance table"),
            ("Limitations", "bias"), ("Conclusion", "we conclude")]


def check(claim, source, kind="finding", ids=("E1",)):
    evidence = {"E1": Evidence(eid="E1", doc_id="a", source="A", page=1, text=source)}
    draft = DraftClaim(text=claim, evidence_ids=list(ids), kind=kind,
                       quote=source.rstrip(".") if ids else "")
    return verify_claim(draft, evidence, {"a"})[0]


@pytest.mark.parametrize("claim,source,status", [
    ("The difference had p < 0.01 overall.", "The difference had p > 0.01 overall.",
     "insufficient"),
    ("The change in loss was 0.5 overall.", "The change in loss was -0.5 overall.",
     "insufficient"),
    ("The model reached perfect accuracy.",
     "The model reached perfect accuracy only on the training subset.", "partial"),
    ("The split leaked patient information.",
     "It is possible the split leaked patient information.", "partial"),
    ("The split leaked patient information.", "The split leaked patient information.",
     "supported"),
])
def test_changed_meaning_is_not_marked_supported(claim, source, status):
    assert check(claim, source).status == status


@pytest.mark.parametrize("kind", ["critique", "interpretation", "proposal"])
def test_statements_without_evidence_are_suppressed(kind):
    assert check("The model is clinically safe.", "x", kind, ids=()).status == "insufficient"


def test_judgement_questions_reach_the_model():
    for question in ("Is Study B trustworthy?", "Which of these should I rely on?",
                     "Could this work in a rural clinic?"):
        assert direct_route(question, 3) is None
    assert direct_route("Show me the evidence for the accuracy", 1) == "inspect_evidence"


def test_model_picks_the_tool_and_query(corpus):
    provider = FakeProvider(tool_calls=[
        {"name": "search_documents", "args": {"query": "external testing other hospital"}}])
    state = ResearchAgent(corpus, provider).run("Could this work in a rural clinic?",
                                                list(corpus.documents))
    assert state["events"][1]["detail"] == "search_documents (chosen by model)"
    assert state["tool_calls"][0].args["query"] == "external testing other hospital"


def long_pdf(tag: str) -> bytes:
    pages = [f"{name}. " + " ".join(f"{name} sentence {i} about {words} of {tag} patients."
                                   for i in range(30)) for name, words in SECTIONS]
    return make_pdf(pages)


def test_summary_keeps_late_sections_of_long_papers(settings):
    store = Corpus(settings)
    for tag in ("alpha", "beta", "gamma"):
        store.add(long_pdf(tag), f"{tag}.pdf")
    hits = [Hit(c, 0.0, facets=(c.text.split(".")[0],))
            for d in store.documents.values() for c in d.chunks]
    items = to_evidence(hits, store, settings.context_token_budget)
    assert sum(store.count_tokens(e.text) for e in items) <= settings.context_token_budget
    assert any(e.shortened for e in items)
    for item in items:
        document = store.documents[item.doc_id]
        assert item.text in document.pages[item.page - 1]  # still an exact passage
    tiny = dataclasses.replace(settings, context_token_budget=400)
    store.settings = tiny
    state = ResearchAgent(store, None).run("Summarize", list(store.documents),
                                           task="summarize_paper")
    assert any("context budget" in note for note in state["answer"].caveats)


def test_semantic_retrieval_is_not_vetoed_by_word_overlap(settings):
    store = Corpus(settings, FakeEmbedder())
    document = store.add(make_pdf([BODY]), "a.pdf")
    provider = FakeProvider()
    ResearchAgent(store, provider).run("How trustworthy would generalisation elsewhere be?",
                                       [document.doc_id])
    assert any("EVIDENCE" in user for _, user in provider.prompts)


def test_conflicts_are_validated_and_model_notes_labelled(corpus):
    reply = {
        "claims": [],
        "conflicts": [
            {"summary": "The studies report different splits.", "evidence_ids": ["E1", "E2"]},
            {"summary": "Only one source.", "evidence_ids": ["E1"]},
            {"summary": "Invented 77% figure.", "evidence_ids": ["E1", "E2"]},
        ],
        "caveats": ["The sample is small.", "Accuracy was really 12.5%."],
    }
    state = ResearchAgent(corpus, FakeProvider([reply])).run(
        "How were images split into training and test sets?", list(corpus.documents))
    answer = state["answer"]
    assert [c.summary for c in answer.conflicts] == ["The studies report different splits."]
    assert "Model note (not verified): The sample is small." in answer.caveats
    assert not any("12.5" in c for c in answer.caveats)


def test_withheld_consent_is_not_reported_as_a_missing_key(corpus):
    agent = ResearchAgent(corpus, None, no_model_reason="Tick the box first.")
    answer = agent.run("What was the test AUC?", list(corpus.documents))["answer"]
    assert answer.message.startswith("Tick the box first.")


def test_query_embedding_failure_falls_back(settings):
    class Breaks(FakeEmbedder):
        def encode_query(self, text):
            raise RuntimeError("boom")

    store = Corpus(settings, Breaks())
    document = store.add(make_pdf([BODY]), "a.pdf")
    assert store.search("patients", [document.doc_id])
    assert "failed" in store.fallback_reason


def test_to_evidence_without_facets_keeps_whole_passages(corpus):
    hits = corpus.search("patients", list(corpus.documents))
    assert not any(e.shortened for e in to_evidence(hits, corpus, 3200))
