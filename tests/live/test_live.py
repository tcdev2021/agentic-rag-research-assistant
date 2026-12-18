"""Opt-in checks against the real services. Skipped unless CITELUMA_LIVE=1.

Keys are read from the environment or .streamlit/secrets.toml and are never printed.
One run makes at most 8 Groq requests, 1 OpenAlex search and 1 Crossref lookup.
"""

import os

import pytest

from src.agent.graph import ResearchAgent
from src.config import Settings, get_secret
from src.discovery import crossref, openalex
from src.discovery.http import ApiClient
from src.models.provider import GroqProvider
from src.retrieval.embedder import load_embedder
from src.retrieval.index import Corpus
from tests.conftest import EXAMPLES

pytestmark = pytest.mark.skipif(
    os.environ.get("CITELUMA_LIVE") != "1", reason="live checks are opt-in (CITELUMA_LIVE=1)")


@pytest.fixture(scope="module")
def corpus() -> Corpus:
    settings = Settings.load()
    embedder, reason = load_embedder(settings.embedding_model, settings.embedding_revision)
    assert embedder, f"The embedding model did not load: {reason}"
    store = Corpus(settings, embedder)
    for path in sorted(EXAMPLES.glob("*.pdf")):
        store.add(path.read_bytes(), path.name)
    return store


def test_real_embedding_model_retrieves_both_facts(corpus):
    question = ("How were images split into training and test sets, and what Dice score did the "
                "3D U-Net reach on the external center?")
    hits = corpus.search(question, list(corpus.documents))
    assert not corpus.keyword_only and not corpus.fallback_reason
    assert any(h.similarity is not None and h.dense_rank for h in hits)
    assert any("images were split" in " ".join(h.chunk.text.lower().split()) for h in hits)
    assert any("0.81" in h.chunk.text and "external" in h.chunk.text.lower() for h in hits)


def test_one_real_groq_answer(corpus):
    key = get_secret("GROQ_API_KEY")
    if not key:
        pytest.skip("GROQ_API_KEY is not set")
    state = ResearchAgent(corpus, GroqProvider(key, corpus.settings)).run(
        "What was the test AUC of the DenseNet-121?", list(corpus.documents))
    answer = state["answer"]
    print(f"outcome={answer.outcome} calls={state['model_calls']} tokens={state['tokens']}")
    for claim in answer.claims:
        print(claim.status, claim.text)
    assert any(
        "0.89" in claim.text and claim.status == "supported"
        and any(c.source.startswith("Teaching Study A") and "0.89" in c.passage
                for c in claim.citations)
        for claim in answer.claims
    ), answer.diagnosis
    assert state["model_calls"] <= 4


def test_one_real_openalex_search():
    with ApiClient() as client:
        records = openalex.search(
            client, openalex.build_search_params("U-Net segmentation", limit=3),
            get_secret("OPENALEX_API_KEY"))
    assert records and records[0].title


def test_one_real_crossref_lookup():
    with ApiClient() as client:
        record = crossref.lookup_doi(client, "10.21105/joss.03021",
                                     get_secret("CROSSREF_MAILTO"))
    assert "seaborn" in record.title.lower()


def test_live_comparison_coverage(corpus):
    key = get_secret("GROQ_API_KEY")
    if not key:
        pytest.skip("GROQ_API_KEY is not set")
    ids = [i for i, doc in corpus.documents.items() if "cxr" in doc.filename]
    assert len(ids) == 2
    state = ResearchAgent(corpus, GroqProvider(key, corpus.settings)).run(
        "Which study provides more reliable evidence, and why? Discuss the methodological "
        "limitations of both studies and explain whether their performance metrics establish "
        "model superiority.", ids)
    answer = state["answer"]
    coverage = {}
    for claim in answer.claims:
        print(claim.heading, claim.status, claim.text)
        coverage.setdefault(claim.heading.strip().lower(), set()).update(
            c.doc_id for c in claim.citations)
    assert state["model_calls"] <= 4
    for heading in ("reliability", "limitations", "comparability"):
        assert coverage.get(heading) == set(ids), (heading, answer.diagnosis, answer.caveats)
