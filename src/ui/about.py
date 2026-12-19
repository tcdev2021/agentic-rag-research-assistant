"""About view: purpose, architecture, credits, limitations and privacy."""

from __future__ import annotations

import streamlit as st

from src.security import safe_url
from src.ui import common, components, state

PORTFOLIO = "https://tcdev.vercel.app/"
GITHUB = "https://github.com/tcdev2021"
DEVELOPER = "Tapas Chandra Dev"
DEVELOPER_BIO = "AI and data engineer · MSc Computational Engineering · medical imaging research"
PIPELINE = [  # LangGraph node, title, what it does, is a loop
    ("prepare", "Understand", "Resolves follow-ups and the papers a question refers to.", False),
    ("route", "Choose a tool", "The model picks search, table, compare or discovery tools.", False),
    ("retrieve", "Retrieve", "BM25 and dense vectors rank passages; rank fusion merges.", False),
    ("assess", "Assess", "Checks coverage; may rewrite the query and retrieve once more.", True),
    ("generate", "Generate", "Claims with evidence IDs and quotes, or a table lookup.", False),
    ("verify", "Verify", "Code checks IDs, quotes, numbers, units and table cells.", True),
    ("finish", "Finish", "Adds caveats, unanswered parts and the recorded workflow.", False),
]
STACK = ["Python 3.12", "Streamlit", "LangGraph", "LangChain", "Groq gpt-oss-20b",
         "BGE-small-en-v1.5", "MiniLM-L6-v2", "FAISS", "BM25S", "Reciprocal rank fusion",
         "pdfplumber", "Pydantic", "HTTPX", "OpenAlex", "Crossref"]
LIMITATIONS = (
    "- English, text-based PDFs only. No OCR; figures and equations in images are not read.\n"
    "- Tables and multi-column layouts can be extracted incorrectly.\n"
    "- Verification checks sources, quotes, numbers and table cells. It cannot prove that a "
    "passage implies a claim, and the second model check can also be wrong.\n"
    "- A few retrieved passages are not a full reading of a paper.\n"
    "- Not for clinical, legal or safety decisions."
)


def _privacy() -> str:
    return (
        f"- {common.DISCLOSURE} Groq's own data terms apply.\n"
        "- Discover sends your search terms, filters or DOI to OpenAlex or Crossref, and your "
        "Crossref contact address if one is configured. Document text is never sent there.\n"
        "- Papers, indexes and chat are held in server memory for your session only. A temporary "
        "file is used while a PDF is parsed and is then deleted. Reset releases session data.\n"
        "- The application stores no document content or conversations, and keeps external "
        "tracing and Streamlit usage statistics turned off.\n"
        "- Whoever hosts this app controls the server and can access what it processes."
    )


def render() -> None:
    cfg = state.settings()
    st.html(components.page_header(
        "About Citeluma", "Citeluma helps researchers, students and engineers find papers, "
        "inspect evidence and compare studies."))
    st.html(components.capability_cards())

    st.subheader("How it works")
    st.caption(f"A LangGraph workflow. The language model (`{cfg.model}`) proposes; code verifies.")
    st.html(components.flow(PIPELINE))

    st.subheader("Technology")
    st.html(components.chips(STACK))

    st.subheader("Developer")
    with st.container(key="card_developer"):
        st.html(f'<div class="cl-dev"><div class="cl-avatar" aria-hidden="true">TD</div><div>'
                f"<strong>{DEVELOPER}</strong><br>"
                f"<span class='cl-muted'>{DEVELOPER_BIO}</span></div></div>")
        columns = st.columns(3)
        columns[0].link_button("Portfolio", PORTFOLIO, icon=":material/language:", width="stretch")
        columns[1].link_button("GitHub profile", GITHUB, icon=":material/code:", width="stretch")
        repository = safe_url(cfg.repository_url)
        if repository:
            columns[2].link_button("Repository", repository, icon=":material/folder_open:",
                                   width="stretch")

    left, right = st.columns(2)
    with left, st.container(key="card_limits"):
        st.subheader("Limitations")
        st.markdown(LIMITATIONS)
    with right, st.container(key="card_privacy"):
        st.subheader("External processing and privacy")
        st.markdown(_privacy())
    st.caption("Third-party software, model, font and data attributions are listed in "
               "`THIRD_PARTY.md`.")
