"""The generation path of the evaluation harness, with a scripted model."""

import json

from evaluation import harness
from src.retrieval.index import Corpus
from tests.conftest import FakeEmbedder, FakeProvider


def test_all_three_systems_produce_metrics(settings, sample_files):
    questions = json.loads((harness.EVAL / "fixtures" / "questions.json").read_text())
    store = Corpus(settings, FakeEmbedder())
    for name, data in sample_files:
        store.add(data, name)
    for system in ("no_retrieval", "dense_rag", "agentic_hybrid"):
        reply = '```json\n{"claims": [{"text": "0.89", "evidence_ids": ["E1"]}]}\n```'
        result = harness.generation_run(store, questions[:2] + questions[-1:], system,
                                        FakeProvider([reply] * 12), pause_s=0)
        summary = result["metrics"]
        assert summary["completed"] == 3, result["failures"]
        assert summary["faithfulness_human"] is None
        if system == "no_retrieval":
            assert summary["routing_accuracy"] is None
            assert summary["automated_citation_support"] is None
