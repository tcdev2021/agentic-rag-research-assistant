"""Track which requested facts an answer actually addresses."""

from __future__ import annotations

import re
from dataclasses import dataclass

from src.agent.evidence import content_terms, normalize, numbers
from src.documents.models import Document
from src.models.schemas import Claim, Evidence
from src.retrieval.index import short_name

_FILLER = set(
    "what how many much does did do which who when where why whether used use uses there have "
    "study paper authors work give tell show list report reported about were was each both "
    "original architecture method model approach value number many total exactly".split()
)
# Words that change which quantity is meant. An answer must carry them too.
_SCOPE = ("trainable", "non-trainable", "learnable", "external", "internal", "validation",
          "testing", "training")
_NUMERIC = re.compile(
    r"(?i)\b(how (?:many|much|large|long)|what (?:\w+ ){0,3}(?:value|number|size|rate|score|"
    r"accuracy|auc|dice|iou|momentum|percentage|count))\b"
)


def _stem(word: str) -> str:
    return word[:6]


@dataclass(frozen=True)
class Need:
    """One requested fact."""

    text: str
    target: frozenset[str]  # at least one must appear, e.g. the noun after "how many"
    terms: frozenset[str]
    scope: frozenset[str]
    numeric: bool


def needs_for(parts: list[str], documents: dict[str, Document]) -> list[Need]:
    names = set()
    for document in documents.values():
        names |= {_stem(w) for w in content_terms(short_name(document.label))}
    result = []
    for part in parts:
        low = normalize(part)
        terms = {_stem(w) for w in content_terms(part) if w not in _FILLER} - names
        after = re.search(r"\bhow (?:many|much) ((?:[\w-]+ ?){1,4})", low)
        target = set()
        if after:
            words = after[1].split()
            stop = next((i for i, w in enumerate(words) if w in
                         {"does", "did", "do", "are", "were", "is", "was", "in"}), len(words))
            target = {_stem(w.rstrip("s")) for w in words[:stop] if w not in _FILLER} - names
        scope = {w for w in _SCOPE if re.search(rf"(?<![\w-]){w}(?![\w-])", low)}
        result.append(Need(part, frozenset(target), frozenset(terms), frozenset(scope),
                           bool(_NUMERIC.search(part))))
    return result


def _matches(need: Need, text: str) -> float:
    """Fraction of the need's words found, or 0 when a required element is missing."""
    low = normalize(text)
    stems = {_stem(w) for w in content_terms(text)}
    found = lambda word: word in stems or any(s.startswith(word) for s in stems)  # noqa: E731
    if need.scope and not all(re.search(rf"(?<![\w-]){w}(?![\w-])", low) for w in need.scope):
        return 0.0
    if need.numeric and not numbers(text, words="all"):
        return 0.0
    if need.target and not any(map(found, need.target)):
        return 0.0
    if not need.terms:
        return 1.0
    return sum(map(found, need.terms)) / len(need.terms)


def unaddressed(needs: list[Need], claims: list[Claim]) -> list[Need]:
    """Requested facts that no kept claim (with its quotation) appears to address."""
    texts = [
        " ".join([c.text, c.heading, *(x.quote for x in c.citations)])
        for c in claims if c.status != "insufficient"
    ]
    return [n for n in needs if not any(_matches(n, t) >= 0.3 for t in texts)]


def closest_sentence(need: Need, evidence: list[Evidence]) -> tuple[str, Evidence] | None:
    """The retrieved sentence most likely to hold the fact. It is a pointer, not an answer."""
    best: tuple[float, str, Evidence] | None = None
    for item in evidence:
        for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z])", " ".join(item.text.split())):
            score = _matches(need, sentence)
            if score >= 0.3 and len(sentence) <= 400 and (best is None or score > best[0]):
                best = (score, sentence, item)
    return (best[1], best[2]) if best else None


def absent_scope(need: Need, documents: list[Document]) -> list[str]:
    """Scope words the question uses that no selected paper contains at all."""
    text = " ".join(normalize(" ".join(d.pages)) for d in documents)
    return sorted(w for w in need.scope if not re.search(rf"(?<![\w-]){w}(?![\w-])", text))
