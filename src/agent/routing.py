"""Deterministic routing for shortcuts and simple lookups, and query rewriting."""

from __future__ import annotations

import re

from src.agent.evidence import content_terms

_INTENTS = {
    "inspect_evidence": r"\b(which (page|passage|section)|where (does|do|is) .*(say|state|report)|"
                        r"show (me )?the (evidence|passage|source))\b",
    "summarize_paper": r"\b(summari[sz]e|summary|overview|tl;?dr)\b",
    "analyze_methodology": r"\b(methodology|reproducib\w+|preprocessing pipeline)\b",
    "extract_results": r"\b(extract|list|tabulate)\b.*\b(results|metrics|datasets)\b",
    "compare_papers": r"\b(compare|comparison|versus|vs\.?|differ(ence)?s? between)\b",
    "identify_research_gaps": r"\b(research gaps?|future (work|directions)|open questions)\b",
    "review_paper": r"\b(critique|peer[- ]review|weakness(es)?|biases)\b",
    "generate_literature_review": r"\b(literature review|synthesi[sz]e)\b",
    "search_academic_papers": r"\b(find|search for|look for) (more |related |recent )?(papers|"
                              r"literature|articles|studies)\b",
    "lookup_doi": r"\b10\.\d{4,9}/\S+",
}
_AMBIGUOUS = re.compile(
    r"(?i)^\s*(help|analy[sz]e|look at|check|what do you think|tell me more|evaluate|assess)\b"
)
# A simple lookup asks for one reported fact.
_LOOKUP = re.compile(
    r"(?i)^\s*(and\s+)?(what|which|how|when|where|who|did|does|do|is|are|was|were|list|give|name|"
    r"report|show)\b"
)
_JUDGEMENT = re.compile(
    r"(?i)\b(trust\w*|reliab\w*|sound|robust|convinc\w*|concern\w*|safe|useful|worth|should|"
    r"could|would|why|think|recommend\w*|deploy\w*|rely|valid\w*|meaningful|believe)\b"
)
_FOLLOW_UP = re.compile(
    r"(?i)^\s*(and|what about|how about|also|why|then)\b"
    r"|\b(it|its|they|their|that|those|this|these|"
    r"the same|the former|the latter)\b"
)
_SYNONYMS = {
    "accuracy": "performance results metric AUC",
    "performance": "results accuracy AUC Dice sensitivity",
    "data": "dataset patients images cohort",
    "dataset": "data patients images cohort split",
    "size": "number of patients images sample",
    "limitations": "limitation bias not evaluated",
    "model": "architecture network backbone",
    "training": "optimizer learning rate epochs loss",
    "validation": "test split evaluation external",
}


def direct_route(question: str, n_selected: int) -> str | None:
    """Return a tool name for a clear request, or None when a model should decide."""
    text = question.lower()
    matched = [name for name, pattern in _INTENTS.items() if re.search(pattern, text)]
    if "compare_papers" in matched and n_selected < 2:
        matched.remove("compare_papers")
    compound = len(matched) > 1 or bool(re.search(r"\b(and then|as well as|and also)\b", text))
    if compound or _AMBIGUOUS.search(question):
        return None
    if matched:
        return matched[0]
    if _LOOKUP.search(question) and not _JUDGEMENT.search(question):
        return "search_documents"
    return None


_SELF_CONTAINED = re.compile(
    r"(?i)\b(study [a-z]|all (?:three |selected )?(?:papers|studies)|research gaps?|"
    r"peer reviewer|compare|across)\b"
)
_ORDINALS = {"first": 0, "second": 1, "third": 2, "fourth": 3, "fifth": 4, "last": -1}
_ORDINAL = re.compile(
    r"(?i)\bthe (first|second|third|fourth|fifth|last) (paper|study|article|one)\b"
    r"(?!\s+(?:to|that|on|of its)\b)"
)
_POINTING = re.compile(r"(?i)\b(?:this|that) (?:paper|study|article)\b")


def is_follow_up(question: str) -> bool:
    """Whether the question cannot be read without the one before it."""
    if _SELF_CONTAINED.search(question):
        return False
    if re.match(r"(?i)\s*(and|also|then|what about|how about|why)\b", question):
        return True
    words = len(question.split())
    if re.search(r"(?i)\b(those|these|the same|the former|the latter)\b", question):
        return words <= 14
    if re.search(r"(?i)\b(it|its|they|their|them)\b", question):
        return words <= 14
    return not content_terms(question) - {"what", "how", "more", "else", "please"}


def resolve_follow_up(question: str, history: list[dict]) -> str:
    """Add the previous question only when the new one depends on it."""
    previous = [h["content"] for h in history if h.get("role") == "user"]
    if previous and is_follow_up(question):
        return f"{previous[-1][:300]} {question}"
    return question


def resolve_reference(question: str, history: list[dict], selected: list[str],
                      documents: dict) -> tuple[list[str] | None, str]:
    """Map "the second study" or "this paper" to a document.

    Returns (documents to use, "") or (None, "") when there is nothing to resolve, or
    (None, message) when the user has to say which paper they mean.
    """
    last = next((h for h in reversed(history) if h.get("role") == "user"), {})
    if match := _ORDINAL.search(question):
        # Prefer the order of the last multi-paper request, else the selection order.
        ordered = next(
            (h["sources"] for h in reversed(history)
             if h.get("role") == "user" and len(h.get("sources", [])) > 1), selected)
        ordered = [d for d in ordered if d in selected]
        index = _ORDINALS[match[1].lower()]
        if index < len(ordered):
            return [ordered[index]], ""
        return None, f"Only {len(ordered)} paper(s) are selected."
    pointing = _POINTING.search(question)
    if pointing or is_follow_up(question):
        focus = [d for d in last.get("focus", []) if d in selected]
        if len(focus) == 1:
            return focus, ""
        if pointing and len(selected) > 1 and len(content_terms(question)) <= 4:
            names = "; ".join(documents[d].label[:60] for d in selected if d in documents)
            return None, f"Which paper do you mean? Selected: {names}."
    return None, ""


_LOCAL_REFERENCE = r"(?:the|this|these|that|our|my|selected|uploaded|original)"
# The verb must open a request, so "what did they find in prior studies" stays local.
_EXTERNAL = re.compile(
    r"(?i)\b(openalex|crossref|semantic scholar|on the web|(?:search|look|find) online|"
    r"external (?:search|literature))\b|\b10\.\d{4,9}/\S+|"
    r"(?:^|[.?!;]\s*|\b(?:please|can you|could you|and|then|to)\s+)"
    r"(?:search|find|discover|recommend|locate|look up|look for|get|suggest)\b"
    rf"(?:\s+(?!{_LOCAL_REFERENCE}\b)[\w-]+){{0,4}}?\s+"
    r"(?:papers|publications|articles|studies|literature)\b"
)


def wants_external(question: str) -> bool:
    """True only for an explicit request to look beyond the selected papers."""
    return bool(_EXTERNAL.search(question))


def rewrite_query(query: str) -> str:
    """Keep content words and add domain synonyms for a second retrieval attempt."""
    terms = sorted(content_terms(query) - {"what", "how", "does", "did", "which", "much", "many"})
    extra = [_SYNONYMS[t] for t in terms if t in _SYNONYMS]
    return " ".join(terms + extra) or query


def coverage(question: str, texts: list[str]) -> float:
    """Fraction of the question's content words found in the retrieved text."""
    wanted = content_terms(question) - {
        "what", "how", "does", "did", "which", "much", "many", "give", "tell", "show", "each",
        "both", "there", "about", "was", "were",
    }
    if not wanted:
        return 1.0
    found = content_terms(" ".join(texts))
    return sum(any(f.startswith(w[:5]) for f in found) for w in wanted) / len(wanted)


def focus_documents(query, documents, selected):
    """Scope explicit study labels or a uniquely matched numbered model to selected PDFs."""
    if re.search(r"\b(all|each|other)\b", query, re.I):
        return selected
    labels = re.findall(r"\bstudy\s+([a-z])\b", query, re.I)
    if len(labels) == 1 and re.search(r"\b(compare|both|versus|vs)\b", query, re.I):
        return selected
    if labels:
        matches = []
        for label in labels:
            found = [d for d in selected if d in documents and re.search(
                rf"\bstudy\s+{label}\b", documents[d].label, re.I)]
            if len(found) != 1:
                return selected
            matches.extend(found)
        return list(dict.fromkeys(matches))
    if re.search(r"\b(all|both|each|compare|across|versus|other)\b", query, re.I):
        return selected
    models = re.findall(r"\b[a-z]{3,}[-‑–]\d+\b", query.lower())
    if len(models) == 1 and all(d in documents for d in selected):
        pattern = re.escape(models[0]).replace(r"\-", "[-‑–]")
        hits = [d for d in selected if any(re.search(rf"\b{pattern}\b", c.text, re.I)
                                          for c in documents[d].chunks)]
        if len(hits) == 1:
            return hits
    return selected
