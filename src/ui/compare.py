"""Compare view: extractive side-by-side table with evidence and CSV export."""

from __future__ import annotations

import streamlit as st

from src.retrieval.compare import NOT_FOUND, comparability_caveats, comparison_table
from src.security import md_escape
from src.ui import components, state
from src.ui.exports import rows_to_csv

GROUPS = {  # heading -> comparison fields shown under it
    "Methodology": ("Study design", "Model", "Baseline"),
    "Datasets": ("Data and sample", "Split"),
    "Results": ("Metrics and results", "Significance"),
    "Limitations": ("Limitations",),
}


def _cell(cell) -> tuple[str, str]:
    """(text, page label); empty text means no evidence was found."""
    if cell.text == NOT_FOUND:
        return "", ""
    return cell.text, f"p. {cell.page}" if cell.page else ""


def _grouped(table: dict, selected: list[str]) -> list:
    """Rows arranged under headings; fields not listed in GROUPS go under 'Other'."""
    known = {field for fields in GROUPS.values() for field in fields}
    layout = {**GROUPS, "Other": tuple(f for f in table if f not in known)}
    groups = []
    for heading, fields in layout.items():
        rows = [(f, [_cell(table[f][d]) for d in selected]) for f in fields if f in table]
        if rows:
            groups.append((heading, rows))
    return groups


def render() -> None:
    store = state.corpus()
    selected = [d for d in st.session_state.selected if d in store.documents]
    st.html(components.page_header(
        "Compare", "Each cell is a sentence copied from that paper. No model is used and nothing "
        "leaves this machine.", components.pill("Extractive", "info", "layers"),
        components.pill("Offline", "success", "lock")))
    if len(selected) < 2:
        st.info("Select two or more papers in the sidebar. You can load the sample papers from the "
                "Workspace.")
        return
    if st.button("Build comparison", type="primary", icon=":material/table_chart:"):
        with st.spinner("Collecting evidence…"):
            st.session_state.comparison = {
                "doc_ids": selected, "table": comparison_table(store, selected)}
    result = st.session_state.comparison
    if not result or result["doc_ids"] != selected:
        st.caption("Build the comparison for the current selection.")
        return
    table = result["table"]
    shown = st.multiselect(
        "Fields to show", list(table), default=list(table), key="compare_fields",
        help="Hide fields that do not matter for your question. The export keeps every field.")
    if not shown:
        st.caption("Choose at least one field to show.")
        return
    names = {d: f"{store.documents[d].label[:60]} [{i + 1}]" for i, d in enumerate(selected)}
    st.html(components.compare_table([names[d] for d in selected], _grouped(
        {f: table[f] for f in shown}, selected)))
    for caveat in comparability_caveats(table):
        st.caption(f"Caveat: {caveat}")
    header = ["Field"]
    for doc_id in selected:
        header += [names[doc_id], f"Page [{selected.index(doc_id) + 1}]",
                   f"Evidence [{selected.index(doc_id) + 1}]"]
    rows = []
    for field, cells in table.items():
        row: list[object] = [field]
        for doc_id in selected:
            cell = cells[doc_id]
            row += [cell.text, cell.page or "", cell.passage]
        rows.append(row)
    st.download_button("Export CSV", rows_to_csv(header, rows), "citeluma-comparison.csv",
                       "text/csv", icon=":material/download:",
                       help="One row per field, with the page and the full evidence passage.")
    st.subheader("Evidence per cell")
    field = st.selectbox("Field", list(table))
    for doc_id in selected:
        cell = table[field][doc_id]
        with st.expander(f"{md_escape(names[doc_id])}: "
                         f"{'page ' + str(cell.page) if cell.page else 'no evidence'}",
                         icon=":material/fact_check:"):
            st.text(cell.text)
            if cell.passage:
                st.code(cell.passage, language=None, wrap_lines=True)
    st.caption("For a written synthesis, use the Compare shortcut in the Workspace.")
