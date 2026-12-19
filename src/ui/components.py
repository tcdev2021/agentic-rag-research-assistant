"""HTML building blocks. Every dynamic value is escaped here, so callers can pass raw text."""

from __future__ import annotations

import html
from collections.abc import Iterable

from src.ui.theme import TONES

OUTCOMES = {  # answer outcome -> (label, tone)
    "answered": ("Answered", "success"), "partial": ("Partly answered", "warning"),
    "evidence_only": ("Evidence only", "info"), "abstained": ("Not found", "neutral"),
    "external_proposal": ("Search proposal", "violet"),
    "clarify": ("Needs clarification", "warning"),
    "error": ("Error", "danger"),
}
STATUS_TONES = {"supported": "success", "partial": "warning", "insufficient": "danger",
                "interpretation": "violet"}
CAPABILITIES = [
    ("message", "Ask &amp; Analyze", "Explore research documents with page-cited questions."),
    ("compass", "Compare &amp; Discover", "Compare methodologies and findings."),
    ("shield", "Verify &amp; Cite", "Inspect the exact supporting evidence behind each claim."),
]
_esc = html.escape


def icon(name: str) -> str:
    return f'<span class="cl-i cl-i-{name}" aria-hidden="true"></span>'


def pill(text: str, tone: str = "neutral", icon_name: str = "") -> str:
    color, background = TONES[tone]
    glyph = icon(icon_name) if icon_name else ""
    return (f'<span class="cl-pill" style="color:{color};background:{background}">'
            f"{glyph}{_esc(text)}</span>")


def cite_chips(eids: Iterable[str]) -> str:
    return "".join(f'<span class="cl-cite" title="Evidence {_esc(e)}">{_esc(e)}</span>'
                   for e in eids)


def row(*items: str) -> str:
    return f'<div class="cl-row">{"".join(items)}</div>'


def page_header(title: str, subtitle: str, *pills: str) -> str:
    return (f'<div class="cl-head"><div><h1>{_esc(title)}</h1><p>{_esc(subtitle)}</p></div>'
            f'<div class="cl-row">{"".join(pills)}</div></div>')


def hero() -> str:
    """Name, subtitle and tagline over the animated artwork (a CSS background)."""
    words = "".join(f"<span>{w}</span>" for w in ("Discover.", "Analyze.", "Verify."))
    return (
        '<section class="cl-hero" aria-label="Citeluma, Agentic RAG Research Assistant">'
        f'<div class="cl-eyebrow">{icon("layers")}Research assistant</div>'
        "<h1>Citeluma</h1><p class=\"cl-sub\">Agentic RAG Research Assistant</p>"
        f'<div class="cl-tagline">{words}</div>'
        '<p class="cl-credit">Built by Tapas Chandra Dev</p></section>'
    )


def capability_cards() -> str:
    cards = "".join(
        f'<div class="cl-cap"><div class="badge">{icon(name)}</div>'
        f'<div><strong>{title}</strong><span class="d">{text}</span></div></div>'
        for name, title, text in CAPABILITIES)
    return f'<div class="cl-grid">{cards}</div>'


def note(text: str) -> str:
    return f'<div class="cl-note">{_esc(text)}</div>'


def empty_state(text: str) -> str:
    return f'<div class="cl-empty">{_esc(text)}</div>'


def where(label: str) -> str:
    return f'<div class="cl-where">{_esc(label)}</div>'


def meter(label: str, used: int, total: int) -> str:
    share = min(100, round(100 * used / total)) if total else 0
    full = " full" if used >= total else ""
    return (f'<div class="cl-meter{full}"><div>{_esc(label)}: {used} of {total}</div>'
            f'<div class="bar" role="progressbar" aria-valuenow="{used}" aria-valuemin="0" '
            f'aria-valuemax="{total}" aria-label="{_esc(label)}">'
            f'<i style="width:{share}%"></i></div></div>')


def side_title(text: str, count: str = "") -> str:
    return f'<div class="cl-side-title"><span>{_esc(text)}</span><span>{_esc(count)}</span></div>'


def status_line(label: str, detail: str, state: str) -> str:
    return (f'<div class="cl-status"><span class="led {state}"></span><div>{_esc(label)}'
            f"<small>{_esc(detail)}</small></div></div>")


def steps(events: list[dict], running: bool = False) -> str:
    """The workflow as a timeline. Only recorded events are shown."""
    items = []
    for index, event in enumerate(events):
        now = running and index == len(events) - 1
        items.append(
            f'<li class="{"now" if now else ""}"><b>{_esc(str(event["step"]))}</b>'
            f'<small>{event["elapsed_s"]:.2f}s</small><br>'
            f'<span class="cl-muted">{_esc(str(event["detail"]))}</span></li>')
    return f'<ol class="cl-steps">{"".join(items)}</ol>'


def activity(events: list[dict]) -> str:
    last = _esc(str(events[-1]["step"])) if events else "Starting"
    return (f'<div class="cl-muted"><span class="cl-dots">{last}</span></div>'
            + steps(events, running=True))


def bar_chart(title: str, rows: list[tuple[str, float, str]], maximum: float = 1.0) -> str:
    """Horizontal bars. Each row is (label, value, display text)."""
    cells = []
    for index, (label, value, text) in enumerate(rows):
        width = max(0.0, min(100.0, 100 * value / maximum))
        cells.append(
            f'<div class="lab">{_esc(label)}</div><div class="track" role="img" '
            f'aria-label="{_esc(label)}: {_esc(text)}"><i class="c{index % 4}" '
            f'style="--w:{width:.1f}%"></i></div><div class="val">{_esc(text)}</div>')
    return (f'<div class="cl-chart"><h4>{_esc(title)}</h4>'
            f'<div class="cl-bars">{"".join(cells)}</div></div>')


def metric_card(label: str, value: str, hint: str = "") -> str:
    return (f'<div class="cl-metric"><div class="k">{_esc(label)}</div>'
            f'<div class="v">{_esc(value)}</div>'
            f'<div class="h">{_esc(hint)}</div></div>')


def metric_grid(cards: list[str]) -> str:
    return f'<div class="cl-metrics">{"".join(cards)}</div>'


def flow(nodes: list[tuple[str, str, str, bool]]) -> str:
    """Pipeline cards: (step name, title, description, is_loop)."""
    cards = "".join(
        f'<div class="cl-node{" loop" if loop else ""}"><div class="n">{_esc(name)}</div>'
        f"<b>{_esc(title)}</b><span>{_esc(text)}</span></div>"
        for name, title, text, loop in nodes)
    return f'<div class="cl-flow">{cards}</div>'


def chips(items: Iterable[str]) -> str:
    return f'<div class="cl-stack">{"".join(f"<span>{_esc(i)}</span>" for i in items)}</div>'


def _cell(header: str, text: str, page: str) -> str:
    if text == "—":  # nothing applies here, as opposed to evidence being missing
        return f'<td class="na" data-label="{_esc(header)}" aria-label="Not applicable">—</td>'
    if not text:
        return f'<td class="none" data-label="{_esc(header)}">Not found in retrieved evidence</td>'
    tag = f'<span class="pg">{_esc(page)}</span>' if page else ""
    return f'<td data-label="{_esc(header)}">{_esc(text)}{tag}</td>'


Cell = tuple[str, str]  # (text, page label); empty text means no evidence


Group = tuple[str, list[tuple[str, list[Cell]]]]


def compare_table(headers: list[str], groups: list[Group]) -> str:
    """Rows grouped under headings, one cell per paper."""
    head = "".join(f'<th scope="col"><span class="num">{i + 1}</span>{_esc(h)}</th>'
                   for i, h in enumerate(headers))
    body = []
    for group, rows in groups:
        body.append(f'<tr class="group"><th colspan="{len(headers) + 1}" scope="colgroup">'
                    f"{_esc(group)}</th></tr>")
        for field, cells in rows:
            tds = "".join(_cell(header, text, page)
                          for header, (text, page) in zip(headers, cells, strict=True))
            body.append(f'<tr><th scope="row">{_esc(field)}</th>{tds}</tr>')
    return (f'<div class="cl-tablewrap" tabindex="0" role="region" aria-label="Comparison table">'
            f'<table class="cl-compare"><thead><tr><th scope="col">Field</th>{head}</tr></thead>'
            f'<tbody>{"".join(body)}</tbody></table></div>')
