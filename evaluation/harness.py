"""Offline evaluation harness. See evaluation/README.md.

Run retrieval comparisons without any key:
    python -m evaluation.harness
Add answer generation (uses GROQ_API_KEY and quota):
    python -m evaluation.harness --with-model
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import datetime as dt
import json
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np

from evaluation import metrics
from src import prompts
from src.agent.evidence import verify_claim
from src.agent.graph import ResearchAgent, _strip_fences
from src.agent.tools import to_evidence
from src.config import ROOT, Settings, get_secret
from src.models.provider import GroqProvider, ProviderError
from src.models.schemas import DraftAnswer
from src.retrieval.embedder import load_embedder
from src.retrieval.index import Corpus, Hit
from src.security import csv_safe, redact

EVAL = ROOT / "evaluation"
BGE = "BAAI/bge-small-en-v1.5"
MINILM = "sentence-transformers/all-MiniLM-L6-v2"
COMMON_CHUNK_TOKENS = 200  # fits MiniLM's 256-token input, so embeddings are compared fairly
NO_RETRIEVAL_PROMPT = (
    "Answer the question briefly from your own knowledge. If you cannot know, say so. "
    'Return JSON: {"claims": [{"text": "..."}], "not_found": []}'
)


def build_corpus(files: list[Path], settings: Settings, model: str | None) -> Corpus | str:
    """Index files; return the reason as a string when the embedding model is unavailable."""
    embedder = None
    if model:
        embedder, reason = load_embedder(model)
        if not embedder:
            return reason
    corpus = Corpus(settings, embedder)
    for path in files:
        corpus.add(path.read_bytes(), path.name)
    return corpus


def doc_ids(corpus: Corpus, names: list[str]) -> list[str]:
    ids = [d for d, doc in corpus.documents.items() if doc.filename in names]
    if len(ids) != len(set(names)):
        raise SystemExit(f"Missing corpus files for {names}")
    return ids


def dense_hits(corpus: Corpus, query: str, ids: list[str], k: int) -> list[Hit]:
    pool = corpus.chunks(ids)
    vectors = corpus.embedder.encode_passages([f"{c.context}\n{c.text}".strip() for c in pool])
    scores = vectors @ corpus.embedder.encode_query(query)
    return [Hit(pool[i], float(scores[i])) for i in np.argsort(-scores)[:k]]


def retrieval_run(corpus: Corpus, questions: list[dict], method: str) -> dict:
    rows, latencies, failures = [], [], []
    for item in questions:
        if not item["answerable"]:
            continue
        ids = doc_ids(corpus, item["documents"])
        started = time.perf_counter()
        if method == "dense":
            hits = dense_hits(corpus, item["question"], ids, 5)
        else:
            hits = corpus.search(item["question"], ids, 5)
        latencies.append(time.perf_counter() - started)
        matches = [metrics.is_relevant(h.chunk.text, h.chunk.filename, h.chunk.page,
                                       item["reference"]) for h in hits]
        scores = metrics.retrieval_scores(matches, len(item["reference"]))
        rows.append(scores)
        if scores["recall_at_5"] < 1:
            failures.append({"id": item["id"], "recall_at_5": scores["recall_at_5"]})
    summary = {key: metrics.mean([r[key] for r in rows]) for key in
               ("recall_at_5", "precision_at_5", "mrr")}
    summary.update(questions=len(rows), latency_p50_s=metrics.percentile(latencies, 0.5),
                   latency_p95_s=metrics.percentile(latencies, 0.95))
    return {"metrics": summary, "failures": failures}


def generation_run(corpus: Corpus, questions: list[dict], system: str, provider,
                   pause_s: float = 2.0) -> dict:
    """Run one of no_retrieval, dense_rag or agentic_hybrid with the same model and budgets."""
    records, review, failures = [], [], []
    cfg = corpus.settings
    for item in questions:
        ids = doc_ids(corpus, item["documents"])
        started = time.perf_counter()
        record: dict = {"routing": None, "support": None, "calls": 0, "tokens": 0}
        try:
            if system == "agentic_hybrid":
                state = ResearchAgent(corpus, provider).run(item["question"], ids)
                answer = state["answer"]
                if answer.outcome in ("error", "evidence_only") and state["errors"]:
                    raise ProviderError("unavailable", state["errors"][-1])
                text = " ".join(c.text for c in answer.claims)
                abstained = answer.outcome == "abstained"
                record.update(calls=state["model_calls"], tokens=state["tokens"],
                              routing=(state["tools_run"] or [None])[0] == item["tool"])
                total = len(answer.claims) + len(answer.suppressed)
                if total:
                    record["support"] = sum(c.status == "supported" for c in answer.claims) / total
            else:
                evidence = []
                if system == "dense_rag":
                    hits = dense_hits(corpus, item["question"], ids, cfg.top_k)
                    evidence = to_evidence(hits, corpus, cfg.context_token_budget)
                    payload = json.dumps({
                        "task": prompts.TASKS["search_documents"], "question": item["question"],
                        "EVIDENCE": [{"id": e.eid, "source": e.source, "page": e.page,
                                      "level": e.level, "text": e.text} for e in evidence]})
                    instructions = prompts.SYSTEM
                else:
                    payload, instructions = item["question"], NO_RETRIEVAL_PROMPT
                reply = provider.complete_json(instructions, payload, cfg.max_output_tokens, 30)
                draft = DraftAnswer.model_validate_json(_strip_fences(reply.text))
                text = " ".join(c.text for c in draft.claims)
                abstained = not draft.claims
                record.update(calls=1, tokens=reply.tokens)
                if system == "dense_rag" and draft.claims:
                    by_id = {e.eid: e for e in evidence}
                    checked = [verify_claim(c, by_id, set(ids))[0] for c in draft.claims]
                    record["support"] = sum(c.status == "supported" for c in checked) / len(checked)
        except (ProviderError, ValueError) as exc:
            failures.append({"id": item["id"], "error": redact(str(exc))[:200]})
            continue
        record["latency"] = time.perf_counter() - started
        record["abstention_correct"] = abstained is not item["answerable"]
        record["correct"] = (
            metrics.terms_match(text, item["expected_terms"]) if item["answerable"] else None
        )
        if record["correct"] is False or not record["abstention_correct"]:
            failures.append({"id": item["id"], "answer": text[:400]})
        records.append(record)
        review.append([system, item["id"], item["question"], item["expected_answer"], text, "", ""])
        time.sleep(pause_s)  # stay within small provider rate limits
    latencies = [r["latency"] for r in records]
    summary = {
        "completed": len(records),
        "expected_terms_match": metrics.mean([r["correct"] for r in records]),
        "abstention_accuracy": metrics.mean([r["abstention_correct"] for r in records]),
        "routing_accuracy": metrics.mean([r["routing"] for r in records]),
        "automated_citation_support": metrics.mean([r["support"] for r in records]),
        "faithfulness_human": None,
        "latency_p50_s": metrics.percentile(latencies, 0.5),
        "latency_p95_s": metrics.percentile(latencies, 0.95),
        "model_calls": sum(r["calls"] for r in records),
        "tokens": sum(r["tokens"] for r in records),
    }
    return {"metrics": summary, "failures": failures, "review_rows": review}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=["fixtures", "research"], default="fixtures")
    parser.add_argument("--questions", type=Path, default=EVAL / "fixtures" / "questions.json")
    parser.add_argument("--corpus", type=Path, default=ROOT / "examples")
    parser.add_argument("--with-model", action="store_true")
    parser.add_argument("--limit", type=int, help="only the first N questions, to save quota")
    args = parser.parse_args()
    fixtures_dir = (EVAL / "fixtures").resolve()
    if args.kind == "research" and args.questions.resolve().is_relative_to(fixtures_dir):
        raise SystemExit("The fixture set cannot be reported as research evaluation.")

    questions = json.loads(args.questions.read_text(encoding="utf-8"))
    questions = questions[: args.limit] if args.limit else questions
    names = sorted({n for q in questions for n in q["documents"]})
    files = [args.corpus / n for n in names]
    # A benchmark indexes more papers than one interactive session is allowed to hold.
    settings = dataclasses.replace(Settings.load(), max_files=1000, max_total_pages=10_000)
    common = dataclasses.replace(settings, chunk_tokens=COMMON_CHUNK_TOKENS, chunk_overlap=40)
    systems: dict[str, dict] = {}
    skipped: dict[str, str] = {}

    keyword = build_corpus(files, settings, None)
    systems["retrieval_bm25"] = retrieval_run(keyword, questions, "hybrid")
    for label, model in (("bge", BGE), ("minilm", MINILM)):
        corpus = build_corpus(files, common, model)
        if isinstance(corpus, str):
            skipped[f"retrieval_dense_{label}"] = corpus
            continue
        systems[f"retrieval_dense_{label}_200tok"] = retrieval_run(corpus, questions, "dense")
    hybrid = build_corpus(files, settings, settings.embedding_model)
    if isinstance(hybrid, str):
        skipped["retrieval_hybrid"] = hybrid
    else:
        systems["retrieval_hybrid"] = retrieval_run(hybrid, questions, "hybrid")

    review_rows: list[list] = []
    if args.with_model:
        key = get_secret("GROQ_API_KEY")
        if not key:
            raise SystemExit("--with-model needs GROQ_API_KEY.")
        if isinstance(hybrid, str):
            raise SystemExit(f"Generation comparison needs the embedding model. {hybrid}")
        provider = GroqProvider(key, settings)
        for system in ("no_retrieval", "dense_rag", "agentic_hybrid"):
            result = generation_run(hybrid, questions, system, provider)
            review_rows += result.pop("review_rows")
            systems[system] = result

    now = dt.datetime.now(dt.UTC)
    artifact = {
        "kind": args.kind,
        "run_date": now.isoformat(timespec="seconds"),
        "config": {
            "provider": "Groq" if args.with_model else None,
            "model": settings.model if args.with_model else None,
            "embedding_models": [BGE, MINILM],
            "embedding_revision": settings.embedding_revision or "latest (not pinned)",
            "settings": dataclasses.asdict(settings),
            "common_chunk_tokens": COMMON_CHUNK_TOKENS,
            "packages": {p: version(p) for p in ("sentence-transformers", "bm25s", "faiss-cpu",
                                                 "langgraph", "langchain-groq")},
            "questions_file": args.questions.name,
        },
        "systems": systems,
        "skipped": skipped,
        "limitations": [
            "expected_terms_match is a string check, not a judgement of correctness.",
            "Faithfulness needs human review and is not filled in automatically.",
            "Retrieval metrics do not apply to the no_retrieval system.",
        ],
    }
    folder = EVAL / ("results" if args.kind == "research" else "fixture_runs")
    folder.mkdir(exist_ok=True)
    stamp = now.strftime("%Y%m%dT%H%M%SZ")
    target = folder / f"{stamp}.json"
    target.write_text(json.dumps(artifact, indent=2), encoding="utf-8")
    if review_rows:
        with (folder / f"{stamp}-human-review.csv").open("w", newline="", encoding="utf-8") as out:
            writer = csv.writer(out)
            writer.writerow(["system", "id", "question", "expected", "answer",
                             "correct (0-1)", "faithful (0-1)"])
            writer.writerows([[csv_safe(v) for v in row] for row in review_rows])
    for name, system in systems.items():
        print(name, json.dumps(system["metrics"]))
    for name, reason in skipped.items():
        print(f"skipped {name}: {reason}")
    print(f"Saved {target.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
