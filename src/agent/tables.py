"""Answer a single value question straight from a captioned table, without a model."""

from __future__ import annotations

import re

from src.agent.evidence import normalize
from src.documents.models import CaptionedTable, Document
from src.models.schemas import Answer, Citation, Claim
from src.retrieval.index import named_documents, short_name

_ALIASES = [
    (r"intersection[ -]over[ -]union", "iou"), (r"\bdsc\b|\bdice (?:score|coefficient)\b", "dice"),
    (r"\batt\b", "attention"), (r"\bparam(?:eter)?s\b", "params"), (r"\bparameter\b", "params"),
]
_METRIC = re.compile(
    r"\b(iou|dice|accuracy|auc|auroc|f1|precision|recall|sensitivity|specificity|params|time|"
    r"distance|error|loss|score|scores|value|values|result|results)\b"
)
# Questions that need reasoning, not a cell.
_REASONING = re.compile(
    r"\b(why|explain|compare|comparison|difference|higher|lower|average|mean of|rank|best|worst|"
    r"better|significant|improvement|change|interpret|versus|vs|relative|summar\w+|review)\b"
)
_QUALIFIER = re.compile(r"\b\d+/\d+\b")
_RANK = re.compile(r"^(?:\d{1,3}\.?|\*+)$")
_TABLE_REF = re.compile(r"\btable\s*(\d+|[ivx]+)\b")


def _canonical(text: str) -> str:
    text = normalize(text)
    for pattern, word in _ALIASES:
        text = re.sub(pattern, word, text)
    return text


def _tokens(label: str) -> tuple[str, ...]:
    """Words of a label, ignoring a parenthetical such as a year or a data split."""
    base = re.sub(r"\([^)]*\)|\[[^\]]*\]", " ", _canonical(label))
    return tuple(re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", base))


def _named(labels: list[str], question: str) -> list[int]:
    """Indices of labels the question names. A longer name beats one contained in it."""
    words = re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", question)
    matched = {}
    for index, label in enumerate(labels):
        tokens = _tokens(label)
        if len("".join(tokens)) >= 3 and all(t in words for t in tokens):
            matched[index] = set(tokens)
    return [i for i, t in matched.items() if not any(t < other for other in matched.values())]


def _label_column(table: CaptionedTable) -> int:
    """Rows are named by the first column, or by the second when the first only ranks them."""
    body = table.rows[1:]
    ranked = all(_RANK.match(r[0]) and re.search(r"[A-Za-z]{2}", r[1]) for r in body)
    return int(len(table.rows[0]) > 2 and ranked)


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", _canonical(text)))


def _covers(table: CaptionedTable, question: str, names: list[str]) -> bool:
    """False when the question pins down something this table says nothing about."""
    ref, own = _TABLE_REF.search(question), _TABLE_REF.search(_canonical(table.caption))
    if ref and (not own or own[1] != ref[1]):
        return False
    text = _words(table.caption + " " + " ".join(c for row in table.rows for c in row))
    rest = _TABLE_REF.sub(" ", question)
    # "3D", "U373" or "2012" must appear somewhere; so must every word of a named other paper.
    needed = {w for w in _words(rest) if any(c.isdigit() for c in w) and not w.isdigit()}
    needed |= {w for w in _words(rest) if re.fullmatch(r"(?:19|20)\d\d", w)}
    for name in names:
        needed |= _words(name)
    return all(w in text or any(w in t.split("-") for t in text) for w in needed)


def _cells(table: CaptionedTable, question: str) -> list[tuple[str, str, str, int, int]]:
    """(row, column, value, row_index, column_index) for every cell the question points to."""
    header, body = table.rows[0], table.rows[1:]
    key = _label_column(table)
    labels_of_rows = [r[key] for r in body]
    rows = _named(labels_of_rows, question)
    # A bare number ("3") counts as a row only next to its column heading ("volume 3").
    head = re.findall(r"[a-z0-9]+", _canonical(header[key]))
    rows += [
        i for i, label in enumerate(labels_of_rows)
        if head and len(label) < 3 and re.search(rf"\b{head[-1]} {re.escape(label)}\b", question)
    ]
    first = key + 1
    if len(set(header[first:])) < len(header) - first:
        return []  # repeated headings: the columns cannot be told apart
    columns = [c + first for c in _named(header[first:], question)]
    wanted = set(_QUALIFIER.findall(question))
    if wanted:  # for example "the 30/120 split"
        columns = [c for c in columns or range(first, len(header))
                   if wanted & set(_QUALIFIER.findall(header[c]))] or columns
    caption = _canonical(table.caption)
    metric = {m.rstrip("s") for m in _METRIC.findall(question)}
    labels = caption + " " + " ".join(_canonical(c) for c in header + labels_of_rows)
    named_metric = any(re.search(rf"\b{m}", labels) for m in metric - {"value", "result"})
    if not rows or not (named_metric or columns):
        return []
    if not columns:
        # All columns, but only when the caption says what the numbers are.
        if not any(re.search(rf"\b{m}\b", caption) for m in metric):
            return []
        columns = list(range(first, len(header)))
    return [(body[r][key], header[c], body[r][c], r + 1, c) for r in rows for c in columns]


def _passage(document: Document, table: CaptionedTable, row: list[str]) -> str:
    """Exact page text from the caption to the matching row."""
    lines = document.pages[table.page - 1].split("\n")
    squash = [re.sub(r"\s+", "", normalize(line)) for line in lines]
    first = re.sub(r"\s+", "", normalize(row[0]))
    values = [re.sub(r"\s+", "", normalize(c)) for c in row[1:] if c]
    start = next((i for i, line in enumerate(lines) if line.strip() and
                  table.caption.startswith(line.strip()[:20])), 0)
    for i, line in enumerate(squash):
        if line.startswith(first) and all(v in line for v in values):
            return "\n".join(lines[min(start, i) : i + 1])
    return table.caption + "\n" + "\n".join(" | ".join(r) for r in (table.rows[0], row))


def lookup(question: str, documents: dict[str, Document], selected: list[str]) -> Answer | None:
    """Return the requested cells, or None when the request is not an unambiguous lookup."""
    text = _canonical(question)
    if _REASONING.search(text) or not _METRIC.search(text):
        return None
    found: dict[tuple[str, str], list[tuple[str, Document, CaptionedTable, int, str]]] = {}
    named = named_documents(question, documents, selected)
    for doc_id in selected:
        document = documents.get(doc_id)
        others = [short_name(documents[d].title) for d in named if d != doc_id]
        for table in document.captioned_tables if document else []:
            if not _covers(table, text, others):
                continue
            for row, column, value, row_index, _ in _cells(table, text):
                key = (" ".join(_tokens(row)), _canonical(column))
                found.setdefault(key, []).append((value, document, table, row_index, column))
    if not found or len(found) > 6:
        return None
    claims, conflicting = [], False
    for entries in found.values():
        values = {re.sub(r"\s+", "", e[0]) for e in entries}
        conflicting |= len(values) > 1
        for value, document, table, row_index, column in entries:
            row = table.rows[row_index]
            passage = _passage(document, table, row)
            citation = Citation(
                eid=f"T{len(claims) + 1}", doc_id=document.doc_id, source=document.label,
                page=table.page, passage=passage, quote=passage.split("\n")[-1],
            )
            number = re.match(r"(?i)table\s*(\w+)", table.caption)
            shown = "not reported (blank or dash in the table)" if value in ("", "-") else value
            label = row[_label_column(table)]
            claims.append(Claim(
                heading=f"Table {number[1] if number else ''} · PDF page {table.page}",
                text=f"{label} — {column}: {shown}", kind="finding",
                status="partial" if len(values) > 1 else "supported", citations=[citation],
                notes=["Read directly from this table; check its caption for units. "
                       "Other tables may report different settings."],
            ))
            if len(values) == 1:
                break  # the same value repeated elsewhere adds nothing
    caveats = ["Tables give different values for the same row and column."] if conflicting else []
    return Answer(
        outcome="partial" if conflicting else "answered", claims=claims, caveats=caveats,
        passages=[c.citations[0] for c in claims],
    )
