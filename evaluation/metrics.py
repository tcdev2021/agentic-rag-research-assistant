"""Metric definitions. None means a value is inapplicable or was not measured."""

from __future__ import annotations

import math

from src.agent.evidence import normalize


def is_relevant(chunk_text: str, filename: str, page: int, references: list[dict]) -> int | None:
    """Return the index of the reference passage this chunk contains, or None."""
    haystack = normalize(chunk_text)
    for index, ref in enumerate(references):
        same_page = ref["file"] == filename and ref["page"] == page
        if same_page and normalize(ref["passage"]) in haystack:
            return index
    return None


def retrieval_scores(matches: list[int | None], n_references: int, k: int = 5) -> dict[str, float]:
    """``matches`` holds, per ranked result, the reference index it satisfies or None."""
    top = matches[:k]
    first = next((rank for rank, m in enumerate(matches, start=1) if m is not None), None)
    return {
        "recall_at_5": len({m for m in top if m is not None}) / n_references,
        "precision_at_5": sum(m is not None for m in top) / k,
        "mrr": 1 / first if first else 0.0,
    }


def mean(values: list[float | None]) -> float | None:
    present = [v for v in values if v is not None]
    return round(sum(present) / len(present), 4) if present else None


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return round(ordered[max(0, math.ceil(fraction * len(ordered)) - 1)], 3)


def terms_match(answer_text: str, expected_terms: list[str]) -> bool | None:
    """Automatic correctness proxy: every expected term appears. Not a human judgement."""
    if not expected_terms:
        return None
    text = normalize(answer_text)
    return all(normalize(term) in text for term in expected_terms)
