"""Re-run the reference-passage experiment with local embeddings and no LLM."""

import argparse
import datetime
import json
from pathlib import Path

from evaluation.real_papers import FOLDER, load, run_system
from src.config import Settings
from src.retrieval.embedder import MODEL_REVISIONS, SentenceEmbedder
from src.retrieval.index import Corpus


def evaluate(model: str, questions: list[dict], pdfs: Path) -> dict:
    encoder = SentenceEmbedder(model)
    built = {}
    for item in questions:
        group = tuple(item["group"])
        if group in built:
            continue
        corpus = Corpus(Settings(), encoder)
        for name in group:
            corpus.add((pdfs / name).read_bytes(), name)
        built[group] = corpus
    # The shared scorer dispatches the plain ranking path and the graph path by name.
    results = {}
    for mode in ("standard", "planned"):
        key = f"{model.split('/')[-1]} {mode}"
        results[key] = run_system(f"{mode}_bm25", questions, built)
        if any(c.keyword_only or c.fallback_reason for c in built.values()):
            raise RuntimeError("Embedding fallback detected. Discarding this run.")
        print(key, results[key]["metrics"], flush=True)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    questions = load("heldout")
    systems = {}
    for model in MODEL_REVISIONS:
        systems.update(evaluate(model, questions, FOLDER / "pdfs"))
    if args.save:
        record = {
            "kind": "research", "title": "Hybrid retrieval on the held-out split",
            "run_date": datetime.date.today().isoformat(),
            "config": {"models": MODEL_REVISIONS, "split": "heldout",
                       "retrieval": "BM25 + normalized FAISS vectors, reciprocal rank fusion",
                       "llm": None, "questions": len(questions),
                       "unanswerable_not_scored": sum(not q["answerable"] for q in questions)},
            "systems": systems,
            "limitations": [
                "AI-authored reference passages, no independent human labeling.",
                "Development has already used this split. No generation or clinical validation.",
                "Tokenizer-dependent chunking may differ between models.",
            ],
        }
        path = FOLDER.parent / "results" / "hybrid_heldout.json"
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
