"""Discover view: OpenAlex search, Crossref DOI lookup and record selection."""

from __future__ import annotations

import datetime as dt
import html

import streamlit as st

from src.config import get_secret
from src.discovery import crossref, openalex
from src.discovery.http import DiscoveryError
from src.discovery.records import Record
from src.discovery.terms import derive_terms
from src.security import md_escape
from src.ui import components, state


def _show(record: Record, index: int) -> None:
    chosen = any(r.key == record.key for r in st.session_state.records)
    with st.container(key=f"card_pub_{index}"):
        tags = [components.pill(str(record.year) if record.year else "Year n/a", "neutral"),
                components.pill(record.venue or "Venue n/a", "neutral"),
                components.pill(f"{record.citations} citations" if record.citations is not None
                                else "Citations n/a", "info")]
        if record.access:
            tags.append(components.pill(record.access, "success" if "open" in record.access.lower()
                                        else "neutral", "lock"))
        tags.append(components.pill(f"{record.source} · {record.level}", "violet"))
        authors = ", ".join(record.authors[:8]) or "Authors not available"
        st.html(
            '<div class="cl-pub">'
            f"<h4>{html.escape(record.title)}</h4>"
            f'<div class="authors">{html.escape(authors)}</div>'
            f'{components.row(*tags)}'
            f'<div class="doi">DOI: {html.escape(record.doi or "not available")}</div></div>')
        if record.abstract:
            with st.expander("Abstract excerpt", icon=":material/notes:"):
                st.text(record.abstract)
                st.caption("Rights in abstracts remain with their authors or publishers.")
        left, right = st.columns(2)
        if record.link:
            left.link_button("Open source", record.link, icon=":material/open_in_new:",
                             width="stretch")
        if right.button("Selected" if chosen else "Select for synthesis", key=f"pick_{index}",
                        disabled=chosen or len(st.session_state.records) >= 5, width="stretch",
                        icon=":material/check:" if chosen else ":material/add:"):
            st.session_state.records.append(record)
            st.rerun()


def _run(action) -> None:
    try:
        with st.spinner("Contacting the metadata service…"):
            st.session_state.results = action()
        if not st.session_state.results:
            st.info("No records matched. Try fewer filters or different terms.")
    except DiscoveryError as exc:
        st.session_state.results = []
        st.error(md_escape(str(exc)))


def render() -> None:
    st.html(components.page_header(
        "Discover", "Search scholarly metadata. Only the text in these boxes is sent; document "
        "text never is. No PDFs are downloaded.",
        components.pill("OpenAlex", "info", "search"),
        components.pill("Crossref", "info", "search")))
    proposal = st.session_state.pop("proposal", None)
    if proposal:
        key = "doi_input" if proposal["type"] == "doi" else "topic_input"
        st.session_state[key] = proposal["value"]
        st.info("A query was filled in below. Edit it if needed, then send it.")

    store = state.corpus()
    if store.documents:
        with st.expander("Derive search terms from a paper", icon=":material/auto_awesome:"):
            doc_id = st.selectbox("Paper", list(store.documents),
                                  format_func=lambda d: store.documents[d].label[:80])
            if st.button("Suggest terms"):
                st.session_state.topic_input = derive_terms(store.documents[doc_id])
                st.session_state.derived = True
    if st.session_state.pop("derived", False):
        st.info("Terms from your paper are in the Topic box. Nothing has been sent. "
                "Review them before searching.")

    api_key = get_secret("OPENALEX_API_KEY")
    with st.form("search"):
        if not api_key:
            st.caption("No OPENALEX_API_KEY is set. Searches use OpenAlex's much smaller keyless "
                       "allowance and may be refused.")
        query, button = st.columns([5, 1], vertical_alignment="bottom")
        topic = query.text_input("Search OpenAlex", key="topic_input", max_chars=300,
                                 placeholder="Topic, method or question, e.g. attention gates")
        submitted = button.form_submit_button("Search", type="primary", width="stretch",
                                              icon=":material/search:")
        with st.expander("Filters", icon=":material/tune:"):
            author = st.text_input("Author", max_chars=120)
            this_year = dt.date.today().year
            a, b = st.columns(2)
            year_from = a.number_input("From year", 1800, this_year + 1, value=None, step=1)
            year_to = b.number_input("To year", 1800, this_year + 1, value=None, step=1)
            open_access = st.checkbox("Open access only")
        st.caption("Pressing Search sends the topic, author and filters above to api.openalex.org.")
    if submitted:
        def search() -> list[Record]:
            with state.api_client() as client:
                author_id = None
                if author.strip():
                    author_id, matched = openalex.find_author(client, author, api_key)
                    st.caption(f"Author matched: {md_escape(matched)}. Check it is the right one.")
                params = openalex.build_search_params(
                    topic, int(year_from) if year_from else None,
                    int(year_to) if year_to else None, author_id, open_access)
                return openalex.search(client, params, api_key)

        _run(search)

    with st.form("doi"):
        field, button = st.columns([5, 1], vertical_alignment="bottom")
        doi = field.text_input("Look up a DOI", key="doi_input", max_chars=200,
                               placeholder="10.xxxx/…")
        looked = button.form_submit_button("Look up", width="stretch", icon=":material/link:")
        st.caption("Pressing Look up sends the DOI to api.crossref.org.")
    if looked:
        def lookup() -> list[Record]:
            with state.api_client() as client:
                return [crossref.lookup_doi(client, doi, get_secret("CROSSREF_MAILTO"))]

        _run(lookup)

    results = st.session_state.results[:10]
    if results:
        st.subheader(f"Results ({len(results)})")
    for index, record in enumerate(results):
        _show(record, index)
    if st.session_state.records:
        st.subheader("Selected for synthesis")
        for record in st.session_state.records:
            st.markdown(f"- {md_escape(record.title)} ({record.level})")
        st.caption("Go to the Workspace and ask for a literature review. These records are never "
                   "treated as full text.")
        st.button("Clear selection", on_click=state.clear_records, icon=":material/clear_all:")
