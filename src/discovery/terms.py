"""Derive editable search terms from a paper. Nothing is sent from here."""

from __future__ import annotations

import re
from collections import Counter

from src.agent.evidence import content_terms
from src.documents.models import Document

_COMMON = set("abstract introduction method methods results study model data table using were was "
              "patients images fictional teaching document publication not figure".split())


def derive_terms(document: Document, limit: int = 8) -> str:
    """Title words first, then frequent words from the first two pages."""
    title = [w for w in re.findall(r"[A-Za-z][A-Za-z\-]{2,}", document.title or "")
             if content_terms(w) and w.lower() not in _COMMON][:6]
    text = " ".join(document.pages[:2]).lower()
    counts = Counter(w for w in re.findall(r"[a-z][a-z\-]{3,}", text)
                     if w not in _COMMON and content_terms(w))
    taken = {w.lower() for w in title}
    frequent = [w for w, n in counts.most_common(30) if n > 1 and w not in taken]
    return " ".join((title + frequent)[:limit])
