"""Code-level verification of model claims against application-issued evidence.

These checks catch missing sources, altered quotes, wrong numbers and misattributed
table cells. They cannot prove that a passage entails a claim, so claims that are not
close paraphrases are marked for a second model check.
"""

from __future__ import annotations

import re
import unicodedata

from src.models.schemas import (
    Citation,
    Claim,
    Conflict,
    DraftClaim,
    DraftConflict,
    Evidence,
)

_STOP = set(
    "a an the of and or to in on for with by from at as is are was were be been this that these "
    "those it its their there which who whom than then also into over under between we our they "
    "study paper authors report reported reports using used use has have had".split()
)
_NUMBER = re.compile(r"(?<![\w.])[-−]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?![\d])")
_UNIT = re.compile(
    r"\s?(%|percent|ms|s\b|seconds?|minutes?|hours?|days?|years?|mm|cm|µm|um|ml|mg|kg|gb|mb|hz|khz|"
    r"patients?|images?|scans?|slices?|studies|participants?|volumes?|epochs?|folds?)",
    re.IGNORECASE,
)
_COMPARISON = re.compile(r"([<>≤≥]=?)\s*([-−]?\d+(?:\.\d+)?)")
_RANKING = re.compile(
    r"(?i)\b(outperform\w*|superior|inferior|better than|worse than|higher than|lower than|"
    r"more accurate|less accurate|best(?!\s+of)|state[- ]of[- ]the[- ]art)\b"
)
_NOVELTY = re.compile(
    r"(?i)(no (prior|previous|existing) (work|study|studies|research)|never (been )?(studied|"
    r"explored|investigated)|first (ever|study|work)|has not been (studied|explored)|"
    r"\bnovel\b|entirely new)"
)


# Typographic variants a model or a PDF may use for the same character.
_FOLD = {ord(c): "'" for c in "‘’‚′"} | {ord(c): '"' for c in "“”„″"} | {
    ord(c): "-" for c in "‐‑‒–—―−﹘－"} | {0xAD: None}


def normalize(text: str) -> str:
    """Fold unicode, hyphenation, quotes and spacing for comparison."""
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    text = text.translate(_FOLD)
    text = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", text)
    return " ".join(text.split()).lower()


def content_terms(text: str) -> set[str]:
    words = re.findall(r"[a-z][a-z0-9\-]{1,}", normalize(text))
    return {w[:-1] if len(w) > 4 and w.endswith("s") else w for w in words if w not in _STOP}


_WORDS = ("one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
          "fifteen sixteen seventeen eighteen nineteen twenty").split()
METRICS = {
    "accuracy": r"\baccuracy\b", "AUC": r"\b(?:auc|auroc|roc[- ]auc)\b",
    "Dice/F1": r"\b(?:dice|dsc|f1)\b", "IoU": r"\b(?:iou|jaccard|intersection over union)\b",
    "sensitivity": r"\b(?:sensitivity|recall)\b", "specificity": r"\bspecificity\b",
    "precision": r"\bprecision\b",
}
_NEGATED = re.compile(
    r"(?i)\b(cannot|can't|does not|do not|insufficient|no evidence|not comparable|"
    r"not directly comparable|neither|unsupported|not supported|no basis|no valid|incomparable|"
    r"should not|must not|not (?:be )?(?:ranked|compared)|not (?:enough|sufficient)|"
    r"cannot be established|is not established)\b"
)
# A statement that two studies cannot be ranked or compared: reasoning, not a reported result.
_NONCOMPARABLE = re.compile(
    r"(?i)\b(?:not|cannot|can't|never|no)\b[^.]{0,40}\b(?:compar\w*|rank\w*|superiority|"
    r"establish\w*)\b|\b(?:incomparable|unsupported)\b|\bnot like[- ]for[- ]like\b"
)
ORDERING_TERMS = re.compile(
    r"(?i)\b(superior(?:ity)?|outperform\w*|better|worse|higher|lower|stronger|best|beats?|"
    r"inferior|prov(?:es?|ing) .{0,30}(?:superior|better))\b"
)
# Words that change which quantity a number refers to.
_MODIFIERS = re.compile(r"(?i)\b(non-trainable|trainable|learnable)\b")
_ABSOLUTE = re.compile(
    r"(?i)\b(?:inherently|always|necessarily|guarantee[sd]?)\b[^.]{0,30}"
    r"\b(?:better|superior|improv\w+|prevents?)\b"
)
_OVERFIT = re.compile(r"(?i)\b(?:is|was|are|were|has|have) (?:clearly |severely )?overfit\w*")


def metric_families(text: str) -> list[str]:
    return [name for name, pattern in METRICS.items() if re.search(pattern, text, re.I)]


def _asserts_ranking(text: str) -> bool:
    """True if the text ranks studies. Saying a ranking is unsupported is not a ranking."""
    for match in _RANKING.finditer(text):
        window = text[max(0, match.start() - 70): match.end() + 70]
        if not (_NEGATED.search(window) or _NONCOMPARABLE.search(window)):
            return True
    return False


def mixes_metrics(text: str) -> bool:
    """Orders two things using different kinds of metric, which the numbers cannot do."""
    return bool(ORDERING_TERMS.search(text) and len(metric_families(text)) > 1
                and not _NEGATED.search(text))


def numbers(text: str, words: str = "none") -> list[tuple[str, str]]:
    """Return (value, unit) pairs, with thousands separators removed.

    ``words`` also reads spelled-out numbers: "all", or "plural" to skip the ambiguous "one".
    """
    text = re.sub(r"\bE\d+\b|\b[Tt]able\s+\d+|\b[Ff]igure\s+\d+", " ", normalize(text))
    text = re.sub(r"\b\d+d\b|\b\d+(?:st|nd|rd|th)\b", " ", text)  # "3d", "2nd" are names
    if words != "none":
        start = 0 if words == "all" else 1
        for value, word in enumerate(_WORDS[start:], start=start + 1):
            text = re.sub(rf"(?<![\w-]){word}(?![\w-])", str(value), text)
    found = []
    for match in _NUMBER.finditer(text):
        unit = _UNIT.match(text, match.end())
        symbol = unit.group(1).rstrip("s") if unit else ""
        found.append((match.group().replace(",", ""), "%" if symbol == "percent" else symbol))
    return found


def quote_offset(quote: str, passage: str) -> bool:
    """Only contiguous text qualifies as a quotation. Gaps can hide negation."""
    wanted = normalize(quote).strip(" \"'").removesuffix(".")
    return len(wanted) >= 8 and wanted in normalize(passage)



def _number_problems(claim: str, sources: list[Evidence]) -> list[str]:
    joined = " ".join(f"{e.context} {e.text}" for e in sources)
    available = numbers(joined, words="all")
    values = {v for v, _ in available}
    problems = []
    stated = {(o, v) for o, v in _COMPARISON.findall(normalize(joined))}
    for operator, value in _COMPARISON.findall(normalize(claim)):
        if (operator, value) not in stated:
            problems.append(f"'{operator} {value}' does not match the comparison in the evidence.")
    # "The two studies differ" counts the cited papers; it is not a reported result.
    count_words = {str(i + 1) for i in range(1, len(_WORDS))} & {
        str(v) for v in (len({e.doc_id for e in sources}), len(sources))}
    for word, value in ((w, str(i + 1)) for i, w in enumerate(_WORDS)):
        if value in count_words:
            claim = re.sub(rf"(?i)\b(?:{word}|{value})\s+(?:\w+\s+)?(?:studies|papers|sources|"
                           r"documents|reports|passages|publications)\b", " ", claim)
    for value, unit in numbers(claim, words="plural"):
        if value not in values:
            problems.append(f"The value {value} does not appear in the cited evidence.")
            continue
        units = {u for v, u in available if v == value}
        in_table = any(value in cell for e in sources for t in e.tables for r in t for cell in r)
        if unit and unit not in units and not in_table:
            problems.append(f"The unit of {value} does not match the cited evidence.")
    return problems


def enclosing_sentences(quote: str, passage: str) -> str:
    """The full sentence(s) around a quote, so that a fragment cannot drop a negation."""
    text, wanted = normalize(passage), normalize(quote).strip(" .\"'")
    start = text.find(wanted)
    if start < 0:
        return quote
    begin = max(text.rfind(mark, 0, start) for mark in (". ", "! ", "? "))
    ends = [i for mark in (". ", "! ", "? ") if (i := text.find(mark, start + len(wanted))) >= 0]
    return text[begin + 2 if begin >= 0 else 0 : min(ends) + 1 if ends else len(text)]


def _wrong_row(claim_terms: set[str], value: str, sources: list[Evidence]) -> str:
    """Name the claim's table row when that row exists but does not hold the value."""
    for evidence in sources:
        for table in evidence.tables:
            rows = {row[0]: row for row in table[1:] if content_terms(row[0])}
            named = [name for name in rows if content_terms(name) <= claim_terms]
            holders = [name for name, row in rows.items()
                       if any(value in [v for v, _ in numbers(cell)] for cell in row[1:])]
            if named and holders and not set(named) & set(holders):
                return f"{value} is in row '{holders[0]}', not row '{named[0]}'."
    return ""


def table_problems(claim: str, sources: list[Evidence]) -> list[str]:
    """A table value must be attributed to its own row and, if ambiguous, column."""
    claim_terms = content_terms(claim)
    problems = []
    for value, _ in numbers(claim):
        if wrong := _wrong_row(claim_terms, value, sources):
            problems.append(wrong)
            continue
        matches = []
        for evidence in sources:
            prose = evidence.text.split("[Extracted table]")[0]
            prose_lines = [ln for ln in prose.split("\n") if value in ln.replace(",", "")]
            # Flattened table rows also appear in page text; only sentences count as prose.
            if any(ln.rstrip().endswith((".", ";", ":")) or "," in ln for ln in prose_lines):
                matches = []
                break
            for table in evidence.tables:
                header = table[0]
                for row in table[1:]:
                    for column, cell in enumerate(row[1:], start=1):
                        if value in [v for v, _ in numbers(cell)]:
                            matches.append((row[0], header[column] if column < len(header) else "",
                                            len(header) - 1))
        if not matches:
            continue
        def fits(row: str, column: str, value_columns: int) -> bool:
            row_terms, column_terms = content_terms(row), content_terms(column)
            row_ok = not row_terms or row_terms <= claim_terms
            return row_ok and (value_columns < 2 or not column_terms
                               or bool(column_terms & claim_terms))
        if not any(fits(*m) for m in matches):
            row, column, _ = matches[0]
            problems.append(
                f"{value} belongs to row '{row}', column '{column}'; the claim does not say so."
            )
    return problems


def is_close_paraphrase(claim: str, quote: str, context: str = "") -> bool:
    """Reserve automatic support for complete statements with matching scope."""
    statement = normalize(claim).rstrip(".")
    quoted = normalize(quote).rstrip(".")
    sentence = normalize(context or quote).rstrip(".")
    # A heading can be joined to the first sentence by PDF extraction.
    if sentence.startswith("results ") and not statement.startswith("results "):
        sentence = sentence.removeprefix("results ")
    if not content_terms(statement) or "?" in sentence or "whether" in sentence.split():
        return False
    if statement == quoted == sentence:
        return True
    # A point estimate may be quoted separately from its trailing confidence interval.
    suffix = sentence.removeprefix(statement)
    return (
        statement == quoted
        and bool(numbers(statement))
        and bool(re.fullmatch(
            r" with a \d+(?:\.\d+)?% confidence interval of -?\d+(?:\.\d+)?"
            r" to -?\d+(?:\.\d+)?", suffix
        ))
    )


_NEGATION = re.compile(
    r"(?i)\b(?:no|not|never|none|neither|nor|without|cannot|can't|lack\w*|absent|unavailable|"
    r"unable|fail\w*)\b|n't\b|\bnon-"
)
_CLAUSE = re.compile(r"[;,\n]|\s(?:and|but|while|whereas)\s|(?<=[.!?])\s+")


def contradicts_source(claim: str, source_text: str) -> bool:
    """True if a clause of the claim has the opposite polarity of its closest source clause.

    Each clause is compared on its own, so a true half cannot hide a flipped half."""
    source_clauses = [(c, _stems(c) - {w[:5] for w in _FRAMING})
                      for c in _CLAUSE.split(source_text) if c.strip()]
    for part in _CLAUSE.split(claim):
        terms = _stems(part) - {w[:5] for w in _FRAMING}
        if len(terms) < 2:
            continue
        best, score = "", 1
        for clause, stems in source_clauses:
            if (overlap := len(terms & stems)) > score:
                best, score = clause, overlap
        if best and score >= 0.5 * len(terms) and (
                bool(_NEGATION.search(part)) != bool(_NEGATION.search(best))):
            return True
    return False


_FRAMING = {
    "never", "none", "neither", "without", "study", "studies", "teaching", "include", "limitation",
    "paper", "author", "report", "reported", "result", "finding", "lack", "used", "use"}


def _stems(value: str) -> set[str]:
    parts = re.findall(r"\d+(?:\.\d+)?|[a-z]+", normalize(value))
    return {w[:5] for w in parts if (len(w) > 2 or w[0].isdigit()) and w not in _STOP}


def _stem_overlap(text: str, sources) -> float:
    """Share of a claim's substantive words that the sources contain (5-letter stems);
    0 unless at least three of them match, so two stray words cannot carry a claim.

    Stricter than the ordinary check: it applies when the model's quotation was discarded, so
    the quotation can no longer vouch for the claim."""
    wanted = _stems(text) - {w[:5] for w in _FRAMING}
    have = _stems(" ".join(f"{e.context} {e.text}" for e in sources))
    shared = len(wanted & have)
    ratio = shared / len(wanted) if wanted else 0.0
    # Three shared words, or most of a very short claim (at least two): a lone shared word is
    # not support, and a short claim cannot share three.
    return ratio if (shared >= 3 or (shared >= 2 and ratio >= 0.6)) else 0.0


def verify_claim(
    draft: DraftClaim, evidence: dict[str, Evidence], selected: set[str]
) -> tuple[Claim, bool]:
    """Return the checked claim and whether it still needs an entailment check."""
    claim = Claim(heading=draft.heading, text=draft.text, kind=draft.kind, status="insufficient")
    ids = list(dict.fromkeys(draft.evidence_ids))
    unknown = [i for i in ids if i not in evidence]
    sources = [evidence[i] for i in ids if i in evidence]
    if unknown:
        claim.notes.append(f"Cites evidence that was never supplied: {', '.join(unknown)}.")
    outside = [e for e in sources if e.doc_id not in selected]
    if outside:
        claim.notes.append("Cites a source that is not selected.")
    sources = [e for e in sources if e.doc_id in selected]
    quote_source = next((e for e in sources if draft.quote and quote_offset(draft.quote, e.text)),
                        None)
    claim.citations = [
        Citation(eid=e.eid, doc_id=e.doc_id, source=e.source, page=e.page, passage=e.text,
                 quote=draft.quote if e is quote_source else "", level=e.level)
        for e in sources
    ]
    if draft.kind == "finding" and _NOVELTY.search(draft.text):
        claim.notes.append("Novelty across the literature cannot be established from these papers.")
        return claim, False
    if mixes_metrics(draft.text):
        claim.notes.append("Different metrics cannot be used to rank models.")
        return claim, False
    source_text = " ".join(f"{e.context} {e.text}" for e in sources)
    missing_words = {w.lower() for w in _MODIFIERS.findall(draft.text)} - {
        w.lower() for w in _MODIFIERS.findall(source_text)}
    if missing_words and draft.kind != "proposal" and not _NEGATED.search(draft.text) \
            and not re.search(r"(?i)\bnot (?:report|state|specif|give)", draft.text):
        claim.notes.append(f"The evidence never says '{sorted(missing_words)[0]}'.")
        return claim, False
    if draft.kind != "proposal" and not _NEGATED.search(draft.text):
        for pattern in (_ABSOLUTE, _OVERFIT):
            if pattern.search(draft.text) and not pattern.search(source_text):
                claim.notes.append("States as certain something the evidence does not show.")
                return claim, False
    cited_docs = {e.doc_id for e in sources}
    kind = draft.kind
    if kind == "finding" and len(cited_docs) > 1 and _NONCOMPARABLE.search(draft.text):
        # "These studies cannot be ranked" is the model's reasoning across papers, so it is
        # labelled as interpretation instead of being held to a quotation.
        kind, claim.kind = "interpretation", "interpretation"
    if len(cited_docs) > 1 and _asserts_ranking(draft.text):
        claim.notes.append(
            "Cross-study ranking is suppressed: matching datasets, splits, endpoints and "
            "protocols have not been established."
        )
        return claim, False
    if kind != "finding":
        # Critique, proposals and synthesis are the model's own view and are labelled as such,
        # but they must still point to the evidence that motivates them.
        if unknown or outside or not sources:
            claim.notes.append("No valid evidence was cited.")
            return claim, False
        problems = _number_problems(draft.text, sources)
        if problems and draft.kind != "proposal":
            claim.notes += problems
            return claim, False
        shared = content_terms(draft.text) & content_terms(source_text)
        # A judgement across papers, or that two things cannot be compared, uses its own words.
        if (draft.kind == "interpretation" and not shared and len({e.doc_id for e in sources}) < 2
                and not _NEGATED.search(draft.text)):
            claim.notes.append("The cited passage is unrelated to this statement.")
            return claim, False
        if _NOVELTY.search(draft.text):
            claim.notes.append("This is a hypothesis scoped to the selected papers only.")
        claim.status = "interpretation"
        return claim, False
    if not sources or unknown or outside:
        claim.notes.append("A finding needs valid evidence.")
        return claim, False
    if all(e.level == "metadata only" for e in sources) and not content_terms(draft.text) <= (
        content_terms(" ".join(e.text for e in sources))
    ):
        claim.notes.append("Metadata alone cannot support this statement.")
        return claim, False
    unquoted = not quote_source
    if draft.quote and unquoted:
        # An inexact quotation is never shown. The statement itself is checked against the
        # cited passages below and, if it passes, by an independent second check.
        claim.notes.append("The model's quotation did not match the cited passage and was "
                           "discarded; the statement was checked against the passage itself.")
    problems = _number_problems(draft.text, sources) or table_problems(draft.text, sources)
    if problems:
        claim.notes += problems
        return claim, False
    support = content_terms(" ".join(f"{e.context} {e.text}" for e in sources))
    terms = content_terms(draft.text)
    overlap = len(terms & support) / len(terms) if terms else 0.0
    # "externally validated" and "external validation" are the same words for this purpose.
    overlap = max(overlap, _stem_overlap(draft.text, sources)) if overlap < 0.25 else overlap
    if overlap < 0.25 or (draft.quote and unquoted and _stem_overlap(draft.text, sources) < 0.3):
        claim.notes.append("The cited passage does not discuss this claim.")
        return claim, False
    if unquoted and contradicts_source(draft.text, " ".join(e.text for e in sources)):
        claim.notes.append("The nearest source sentence has the opposite polarity (negation).")
        return claim, False
    if quote_source and is_close_paraphrase(
        draft.text, draft.quote, enclosing_sentences(draft.quote, quote_source.text)
    ):
        claim.status = "supported"
        return claim, False
    claim.status = "partial"
    if quote_source and sum(quote_offset(draft.quote, e.text) for e in evidence.values()) > 1:
        claim.notes.append("The quotation appears in more than one passage; check the source.")
    claim.notes.append("Wording differs from the source; support was not independently checked.")
    return claim, True


def apply_verdict(claim: Claim, verdict: str) -> None:
    """Apply a second-pass entailment verdict to a claim that needed one."""
    claim.notes = [n for n in claim.notes if not n.startswith("Wording differs")]
    if verdict == "supported":
        claim.status = "supported"
        claim.notes.append("Paraphrase; support judged by a second model check.")
    elif verdict == "partial":
        claim.status = "partial"
        claim.notes.append("A second model check found only partial support.")
    else:
        claim.status = "insufficient"
        claim.notes.append("A second model check found the passage does not support this.")


_CONTEXT = re.compile(
    r"(?i)\b(?:different|differing|differ(?:s|ent)? in|another|distinct)\b[^.]{0,50}\b(?:splits?|"
    r"metrics?|protocols?|datasets?|cohorts?|populations?|endpoints?|thresholds?|settings?|"
    r"training|evaluation|test sets?)\b|\bnot (?:directly )?comparable\b|\bincomparable\b|"
    r"\bnot like[- ]for[- ]like\b")
_SPLIT_UNIT = re.compile(r"(?i)\b(patient|subject|participant|image|slice|scan|study)[- ]level\b|"
                         r"\bsplit (?:by|at the level of) (patient|image|subject)")


def conflict_kind(summary: str, sources: list[Evidence]) -> str:
    """Passages that differ only in what was measured or how data were split do not conflict.

    A real conflict needs the same quantity under the same conditions. Different metric
    families, split units or datasets across two documents make the difference one of design."""
    if _CONTEXT.search(summary):
        return "non_comparable"
    docs = {e.doc_id for e in sources}
    if len(docs) < 2:
        return "conflict"
    families = [frozenset(metric_families(e.text)) for e in sources]
    if all(families) and len(set(families)) > 1 and not frozenset.intersection(*families):
        return "non_comparable"
    units = [frozenset(m.group(0).lower() for m in _SPLIT_UNIT.finditer(e.text)) for e in sources]
    if all(units) and not frozenset.intersection(*units):
        return "non_comparable"
    return "conflict"


def check_conflict(draft: DraftConflict, evidence: dict[str, Evidence]) -> Conflict | None:
    """Keep a reported conflict only if it cites two real passages and adds no new numbers."""
    ids = [i for i in dict.fromkeys(draft.evidence_ids) if i in evidence]
    if len(ids) < 2 or len(ids) != len(set(draft.evidence_ids)):
        return None
    sources = [evidence[i] for i in ids]
    if _number_problems(draft.summary, sources):
        return None
    return Conflict(summary=draft.summary, kind=conflict_kind(draft.summary, sources),
                    citations=[
        Citation(eid=e.eid, doc_id=e.doc_id, source=e.source, page=e.page, passage=e.text,
                 level=e.level) for e in sources])


def numbers_are_grounded(text: str, sources: list[Evidence]) -> bool:
    return not _number_problems(text, sources)


def citation_from_passage(item: Evidence) -> Citation:
    return Citation(eid=item.eid, doc_id=item.doc_id, source=item.source, page=item.page,
                    passage=item.text, level=item.level)
