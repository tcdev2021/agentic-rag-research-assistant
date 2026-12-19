"""Split a compound question into the separate facts it asks for."""

from __future__ import annotations

import re

_WH = r"(?:how|what|which|where|when|who|why|whether|did|does|do|is|are|was|were)"
# Instructions about the form of the answer are not facts to retrieve.
_INSTRUCTION = re.compile(
    r"(?i)(?:^|(?<=[.?!]))\s*(?:please\s+)?(?:provide|cite|include|give|show|add|support)\b"
    r"[^.?!]{0,60}\b(?:citations?|page numbers?|sources?|supporting (?:evidence|passages?))\b"
    r"[^.?!]{0,40}[.!?]?"
)
_SPLIT = re.compile(
    r"(?i)(?:\?\s+(?:(?:and|also)[, ]+)?|;\s+|"
    rf",?\s+(?:and|as well as|and also)\s+(?={_WH}\b)|"
    r",?\s+and\s+(?=the (?:total |exact )?(?:number|size|value|count|rate)\b))"
)


def strip_instructions(question: str) -> str:
    return _INSTRUCTION.sub(" ", question).strip() or question.strip()


def split_question(question: str, limit: int = 4) -> list[str]:
    """Return one string per requested fact; a simple question comes back unchanged."""
    cleaned = strip_instructions(question)
    cleaned = re.sub(
        r"(?i)(?<=[.?!])\s*(?:please )?(?:provide|include|give|show) "
        r"(?:the )?(?:exact values? and )?(?:supporting )?page references?[.!?]?\s*$",
        "", cleaned,
    )
    parts = [p.strip(" ,?.") for p in _SPLIT.split(cleaned)]
    parts = [p for p in parts if len(re.findall(r"[A-Za-z0-9]{2,}", p)) >= 3]
    return parts[:limit] if len(parts) > 1 else [cleaned]
