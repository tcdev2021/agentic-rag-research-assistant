"""Retrieval evaluation on real, openly licensed papers. No model, key or download of weights.

    python -m evaluation.fetch_papers            # downloads the PDFs listed in the manifest
    python -m evaluation.real_papers --split all
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import platform
import time
from importlib.metadata import version
from pathlib import Path

from evaluation import metrics
from src.agent.graph import ResearchAgent
from src.agent.routing import wants_external
from src.config import ROOT, Settings
from src.retrieval.index import Corpus

FOLDER = ROOT / "evaluation" / "papers"
SYSTEMS = ("standard_bm25", "planned_bm25")


def load(split: str) -> list[dict]:
    names = ("dev", "heldout") if split == "all" else (split,)
    return [q for n in names
            for q in json.loads((FOLDER / f"questions_{n}.json").read_text(encoding="utf-8"))]


def corpora(questions: list[dict], pdfs: Path) -> dict[tuple, Corpus]:
    built = {}
    for question in questions:
        group = tuple(question["group"])
        if group not in built:
            built[group] = Corpus(Settings())
            for name in group:
                built[group].add((pdfs / name).read_bytes(), name)
    return built


def passages(system: str, corpus: Corpus, question: str) -> list[tuple[str, int, str]]:
    """Ranked (filename, page, text) as each system would hand them to a model."""
    ids = list(corpus.documents)
    if system == "standard_bm25":  # one query, no decomposition or retry
        return [(h.chunk.filename, h.chunk.page, h.chunk.text)
                for h in corpus._rank(question, ids, 5)]
    state = ResearchAgent(corpus, None).run(question, ids)
    return [(corpus.documents[e.doc_id].filename, e.page, e.text) for e in state["evidence"]]


def score_passages(found: list[tuple[str, int, str]], references: list[dict]) -> dict:
    """One passage may satisfy several references, as when two facts share a paragraph."""
    matches = [
        {i for i, ref in enumerate(references)
         if metrics.is_relevant(text, name, page, [ref]) is not None}
        for name, page, text in found
    ]
    top = matches[:5]
    first = next((rank for rank, m in enumerate(matches, start=1) if m), None)
    return {
        "recall_at_5": len(set().union(*top)) / len(references),
        "precision_at_5": sum(map(bool, top)) / 5,
        "mrr": 1 / first if first else 0.0,
    }


def run_system(system: str, questions: list[dict], built: dict) -> dict:
    rows, latencies, failures = [], [], []
    for item in questions:
        if not item["answerable"]:
            continue
        started = time.perf_counter()
        found = passages(system, built[tuple(item["group"])], item["question"])
        latencies.append(time.perf_counter() - started)
        score = score_passages(found, item["reference"])
        every = score["recall_at_5"] == 1
        rows.append(score | {"all_facts": float(every), "multi": len(item["reference"]) > 1})
        if not every:
            failures.append({"id": item["id"], "question": item["question"],
                             "recall_at_5": score["recall_at_5"]})
    summary = {key: metrics.mean([r[key] for r in rows])
               for key in ("recall_at_5", "precision_at_5", "mrr", "all_facts")}
    summary["all_facts_multipart"] = metrics.mean([r["all_facts"] for r in rows if r["multi"]])
    summary.update(
        questions=len(rows), multipart_questions=sum(r["multi"] for r in rows),
        latency_p50_s=metrics.percentile(latencies, 0.5),
        latency_p95_s=metrics.percentile(latencies, 0.95), model_calls=0,
    )
    return {"metrics": summary, "failures": failures}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("dev", "heldout", "all"), default="heldout")
    parser.add_argument("--pdfs", type=Path, default=FOLDER / "pdfs")
    parser.add_argument("--save", action="store_true", help="write evaluation/results/")
    args = parser.parse_args()
    splits = ("dev", "heldout") if args.split == "all" else (args.split,)
    for split in splits:
        questions = load(split)
        built = corpora(questions, args.pdfs)
        systems = {name: run_system(name, questions, built) for name in SYSTEMS}
        for name, result in systems.items():
            print(split, name, json.dumps(result["metrics"]))
        if not args.save:
            continue
        artifact = {
            "kind": "research",
            "title": f"Retrieval only, {split} questions",
            "run_date": f"{dt.date.today().isoformat()} {split}",
            "config": {
                "split": split, "papers": sorted({n for q in questions for n in q["group"]}),
                "questions": len(questions),
                "unanswerable_not_scored": sum(not q["answerable"] for q in questions),
                "retrieval": "BM25 keyword only; no embedding model", "seed": "deterministic",
                "model": "none", "python": platform.python_version(),
                "bm25s": version("bm25s"), "pdfplumber": version("pdfplumber"),
                "local_questions_flagged_external": sum(
                    wants_external(q["question"]) for q in questions),
            },
            "systems": systems,
            "limitations": [
                "Measures passage retrieval only. Answer correctness, citation support, "
                "abstention and model tool choice were not measured.",
                "Dense, hybrid and MiniLM systems were not run: model weights were unavailable.",
                "Short software papers from one journal; not representative of clinical or "
                "table-heavy research.",
                "Questions and reference passages were written by the AI developer from the "
                "extracted text and have not been checked by a person.",
            ],
        }
        (ROOT / "evaluation" / "results").mkdir(exist_ok=True)
        path = ROOT / "evaluation" / "results" / f"retrieval_{split}.json"
        path.write_text(json.dumps(artifact, indent=2, ensure_ascii=False), encoding="utf-8")
        print("saved", path.relative_to(ROOT))


if __name__ == "__main__":
    main()
