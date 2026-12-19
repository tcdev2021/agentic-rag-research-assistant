"""Rendering shared by several views."""

from __future__ import annotations

import html
import re

import streamlit as st

from src.config import ROOT, get_secret
from src.models.schemas import Answer, Citation, Claim
from src.security import md_escape, safe_markdown
from src.ui import components, state
from src.ui.exports import LABELS, NOT_REPORTED, comparison_grid, grid_extras

DISCLOSURE = (
    "To generate answers, your question, selected passages and short conversation context are "
    "sent to the model provider (Groq). Do not upload confidential, personal or patient data."
)
LOGO = ROOT / "assets" / "logo_light.svg"
ICON = ROOT / "assets" / "icon.svg"


def show_passage(citation: Citation) -> None:
    where = f"page {citation.page}" if citation.page else citation.level
    st.html(components.row(components.cite_chips([citation.eid]),
                           f'<span class="cl-muted">{html.escape(citation.source)} · {where} '
                           f"· {html.escape(citation.level)}</span>"))
    st.html(passage_html(citation.passage, citation.quote))


def passage_html(passage: str, quote: str) -> str:
    """The escaped passage with the quoted words marked. All content is treated as text."""
    words = [re.escape(w) for w in quote.split()]
    match = re.search(r"\s+".join(words), passage, re.IGNORECASE) if words else None
    if match:
        body = (html.escape(passage[: match.start()]) + "<mark>" + html.escape(match.group())
                + "</mark>" + html.escape(passage[match.end():]))
    else:
        body = html.escape(passage)
        if quote:
            body = f"<em>Quoted: {html.escape(quote)}</em><br>{body}"
    return f'<div class="cl-passage" tabindex="0">{body}</div>'


def _claim(claim: Claim) -> None:
    st.markdown(safe_markdown(claim.text))
    tags = [components.pill(LABELS[claim.status], components.STATUS_TONES[claim.status],
                            "check" if claim.status == "supported" else "dot")]
    if claim.kind not in ("finding", "interpretation"):
        tags.append(components.pill(claim.kind, "neutral"))
    st.html(components.row(*tags, components.cite_chips(c.eid for c in claim.citations)))
    for note in claim.notes:
        st.caption(md_escape(note))


def _comparison(grid: tuple[list[str], list[list[str]]]) -> None:
    header, rows = grid
    cells = [(row[0], [("" if c == NOT_REPORTED else c, "") for c in row[1:]])
             for row in rows]
    st.html(components.compare_table(header[1:], [("Comparison", cells)]))


def render_answer(answer: Answer, events: list[dict], key: str) -> None:
    """Show a validated answer with its sources and the real workflow events."""
    label, tone = components.OUTCOMES.get(answer.outcome, (answer.outcome, "neutral"))
    st.html(components.row(components.pill(label, tone)))
    if answer.message and not (answer.not_found and answer.outcome == "abstained"):
        notify = st.info if answer.outcome != "error" else st.error
        notify(md_escape(answer.message))
    if getattr(answer, "diagnosis", ""):
        st.info(md_escape(answer.diagnosis))
    heading = None
    grid = comparison_grid(answer.claims)
    if grid:
        _comparison(grid)
        for note in dict.fromkeys(n for claim in answer.claims for n in claim.notes):
            st.caption(md_escape(note))
    for claim in grid_extras(answer.claims) if grid else answer.claims:
        if claim.heading and claim.heading != heading:
            heading = claim.heading
            st.markdown(f"#### {md_escape(heading)}")
        _claim(claim)
    for conflict in answer.conflicts:
        if conflict.kind == "non_comparable":
            st.info(f"**Not directly comparable** (a difference in design, not a "
                    f"contradiction): {safe_markdown(conflict.summary)}")
        else:
            st.warning(f"**Possible conflict between sources** (reported by the model; check "
                       f"both): {safe_markdown(conflict.summary)}")
        st.html(components.cite_chips(c.eid for c in conflict.citations))
    if answer.not_found:
        st.markdown("**Not found in retrieved evidence:** "
                    + md_escape("; ".join(answer.not_found)))
    for caveat in answer.caveats:
        st.caption(f"Caveat: {md_escape(caveat)}")
    if answer.proposal:
        label = "DOI" if answer.proposal["type"] == "doi" else "search query"
        st.text(f"Proposed external {label}: {answer.proposal['value']}")
        if st.button("Review in Discover", key=f"proposal_{key}", type="primary"):
            st.session_state.proposal = answer.proposal
            st.switch_page(st.session_state.pages["discover"])
    if answer.suppressed:
        with st.expander(f"Suppressed statements ({len(answer.suppressed)})"):
            st.caption("These failed verification. Do not treat them as findings.")
            for claim in answer.suppressed:
                _claim(claim)
    if answer.passages:
        cited = [c for claim in answer.claims for c in claim.citations]
        cited += [c for conflict in answer.conflicts for c in conflict.citations]
        shown = {c.eid: c for c in answer.passages}
        shown.update({c.eid: c for c in cited})
        with st.expander(f"Sources ({len(shown)})", icon=":material/fact_check:",
                         expanded=answer.outcome == "evidence_only" and len(shown) <= 3):
            for citation in shown.values():
                show_passage(citation)
    if events:
        with st.expander("Workflow", icon=":material/account_tree:"):
            st.html(components.steps(events))


def model_status() -> tuple[str, str, str]:
    """(label, detail, led state) for the answer model."""
    cfg = state.settings()
    if not get_secret("GROQ_API_KEY"):
        return "Evidence-only mode", "No GROQ_API_KEY configured", ""
    if not st.session_state.consent:
        return "Model paused", "Waiting for your consent in the Workspace", "wait"
    return "Model ready", f"{cfg.model} via Groq", "ok"


def retrieval_status() -> tuple[str, str, str]:
    store = state.corpus()
    if store.keyword_only and not store.documents and not store.fallback_reason:
        phase = state.embedder_state(state.settings())
        if phase == "loading":
            return "Retrieval", "Embedding model loading in the background", "wait"
        if phase == "ready":
            return "Hybrid retrieval", "BM25 and dense vectors, fused", "ok"
    if store.keyword_only or store.fallback_reason:
        reason = store.fallback_reason or st.session_state.embedder_note or (
            "The embedding model is not available.")
        return "Keyword search", reason, "wait"
    return "Hybrid retrieval", "BM25 and dense vectors, fused", "ok"


def sidebar() -> None:
    """Document selection, capacity, service status and session reset."""
    store = state.corpus()
    cfg = store.settings
    with st.sidebar:
        st.html(components.side_title("Papers", f"{len(store.documents)} loaded"))
        if store.documents:
            st.multiselect(
                "Use in answers", list(store.documents), key="selected",
                format_func=lambda d: store.documents[d].label[:70],
            )
        else:
            st.caption("No papers yet. Add some in the Workspace.")
        st.html(components.meter("Files", len(store.documents), cfg.max_files)
                + components.meter("Pages", store.total_pages, cfg.max_total_pages))
        for doc_id, document in list(store.documents.items()):
            chosen = doc_id in st.session_state.selected
            with st.expander(md_escape(document.filename), icon=(
                    ":material/check_circle:" if chosen else ":material/radio_button_unchecked:")):
                st.text(f"Title: {document.title or 'not identified'}")
                st.text(f"Authors: {', '.join(document.authors) or 'not identified'}")
                st.text(f"Year: {document.year or 'not identified'}")
                st.text(f"Pages: {document.page_count}")
                for field, origin in document.provenance.items():
                    st.caption(f"{field.title()} from {origin}")
                st.button("Remove", key=f"remove_{doc_id}", on_click=state.remove_document,
                          args=(doc_id,), icon=":material/delete:")
        st.html(components.side_title("Status"))
        st.html("".join(components.status_line(*part)
                        for part in (model_status(), retrieval_status())))
        st.html(components.side_title("Session"))
        st.button("Reset session", on_click=state.reset, icon=":material/restart_alt:",
                  help="Removes all papers, chat and results from this session.", width="stretch")
        st.caption("Held in memory for this session only.")


def show_notices() -> None:
    for level, message in st.session_state.notices:
        getattr(st, level)(md_escape(message))
    st.session_state.notices = []
