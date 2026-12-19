"""Markdown and CSV exports. Untrusted content is escaped or neutralised."""

from __future__ import annotations

import csv
import io

from src.agent.requirements import DIMENSIONS
from src.models.schemas import Answer, Claim
from src.security import csv_safe, md_escape, safe_markdown

LABELS = {"supported": "Supported", "partial": "Partially supported",
          "insufficient": "Insufficient evidence", "interpretation": "AI interpretation"}


NOT_REPORTED = "Not reported in retrieved evidence"


def _is_comparison(claims: list[Claim]) -> bool:
    headings = {name for name, _ in DIMENSIONS} | {"Comparability"}
    return bool(claims) and all(c.heading in headings for c in claims)


def comparison_grid(claims: list[Claim]) -> tuple[list[str], list[list[str]]] | None:
    """Lay comparison claims out as topic by study, or None if they are not a comparison.

    A cell is "—" when nothing applies to that study, and "Not reported in retrieved
    evidence" when other studies have content for the topic but this one has none. Claims that
    cite several studies get their own column only if more than one topic needs it; otherwise
    they are listed under the table (see grid_extras)."""
    if not _is_comparison(claims):
        return None
    sources = list(dict.fromkeys(c.source for claim in claims for c in claim.citations))
    if len(sources) < 2:
        return None
    cells: dict[tuple[str, str], list[str]] = {}
    for claim in claims:
        cited = {c.source for c in claim.citations}
        column = next(iter(cited)) if len(cited) == 1 else "Across studies"
        refs = " ".join(f"[{c.eid}]" for c in claim.citations)
        cells.setdefault((claim.heading, column), []).append(
            f"{claim.text} ({LABELS[claim.status]}) {refs}")
    across = {h for h, c in cells if c == "Across studies"}
    if len(across) < 2:
        cells = {k: v for k, v in cells.items() if k[1] != "Across studies"}
        columns = sources
    else:
        columns = [*sources, "Across studies"]
    headings = list(dict.fromkeys(k[0] for k in cells))
    used = [c for c in columns if any(key[1] == c for key in cells)]
    rows = []
    for heading in headings:
        has_study = any(cells.get((heading, s)) for s in sources)
        row = [heading]
        for column in used:
            if cells.get((heading, column)):
                row.append(" ".join(cells[(heading, column)]))
            else:
                row.append(NOT_REPORTED if has_study and column != "Across studies" else "—")
        rows.append(row)
    return None if len(used) < 2 else (["Topic", *used], rows)


def grid_extras(claims: list[Claim]) -> list[Claim]:
    """Cross-study claims that have no column in the grid and so are listed beside it."""
    grid = comparison_grid(claims)
    if not grid or "Across studies" in grid[0]:
        return []
    return [c for c in claims if len({x.source for x in c.citations}) != 1]


def answer_to_markdown(answer: Answer) -> str:
    lines: list[str] = []
    if answer.message and not (answer.not_found and answer.outcome == "abstained"):
        lines.append(f"_{md_escape(answer.message)}_")
    heading = None
    cited: dict[str, object] = {}
    grid = comparison_grid(answer.claims)
    if grid:
        def row(cells: list[str]) -> str:
            return "| " + " | ".join(safe_markdown(c).replace("|", "/").replace("\n", " ")
                                     for c in cells) + " |"
        lines += [row(grid[0]), "|" + " --- |" * len(grid[0]), *map(row, grid[1])]
        cited.update({c.eid: c for claim in answer.claims for c in claim.citations})
    for claim in grid_extras(answer.claims) if grid else answer.claims:
        if claim.heading and claim.heading != heading:
            heading = claim.heading
            lines.append(f"\n**{md_escape(heading)}**")
        refs = " ".join(f"[{c.eid}]" for c in claim.citations)
        label = LABELS[claim.status]
        if claim.kind in ("critique", "proposal"):
            label += f" · {claim.kind}"
        lines.append(f"- {safe_markdown(claim.text)} ({label}) {refs}")
        cited.update({c.eid: c for c in claim.citations})
    for conflict in answer.conflicts:
        refs = " ".join(f"[{c.eid}]" for c in conflict.citations)
        summary = safe_markdown(conflict.summary)
        label = ("Not directly comparable (model-reported)" if conflict.kind == "non_comparable"
                 else "Possible conflict (model-reported)")
        lines.append(f"\n{label}: {summary} {refs}")
        cited.update({c.eid: c for c in conflict.citations})
    if answer.not_found:
        lines.append("\nNot found in retrieved evidence: "
                     + "; ".join(map(md_escape, answer.not_found)))
    if answer.diagnosis:
        lines.append(f"\nWhy this is incomplete: {md_escape(answer.diagnosis)}")
    lines += [f"\nCaveat: {md_escape(c)}" for c in answer.caveats]
    if not answer.claims:
        cited = {c.eid: c for c in answer.passages}
    if cited:
        lines.append("\nSources")
        for eid, citation in cited.items():
            where = f"page {citation.page}" if citation.page else citation.level
            excerpt = citation.quote or citation.passage[:240]
            lines.append(f"- [{eid}] {md_escape(citation.source)}, {where}: "
                         f"“{md_escape(excerpt)}”")
    return "\n".join(lines)


def conversation_to_markdown(messages: list[dict]) -> str:
    parts = ["# Citeluma conversation",
             "Generated answers can be wrong. Check every statement against its source."]
    for message in messages:
        if message["role"] == "user":
            parts.append(f"## Question\n{md_escape(message['content'])}")
        elif message.get("answer"):
            parts.append(answer_to_markdown(message["answer"]))
        else:
            parts.append("_This answer was removed because a source it used was removed._")
    return "\n\n".join(parts) + "\n"


def rows_to_csv(header: list[str], rows: list[list[object]]) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer, quoting=csv.QUOTE_ALL, lineterminator="\r\n")
    writer.writerow([csv_safe(cell) for cell in header])
    writer.writerows([[csv_safe(cell) for cell in row] for row in rows])
    return buffer.getvalue()
