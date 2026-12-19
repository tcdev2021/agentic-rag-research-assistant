"""Workspace view: add papers, ask questions, inspect evidence."""

from __future__ import annotations

import logging

import streamlit as st

from src.config import get_secret
from src.models.schemas import Answer
from src.security import md_escape
from src.ui import common, components, state
from src.ui.exports import answer_to_markdown, conversation_to_markdown

SHORTCUTS = {  # label -> (task, prompt, icon)
    "Summarize": ("summarize_paper", "Summarize the selected papers.", "summarize"),
    "Methodology": ("analyze_methodology", "Analyze the methodology of the selected papers.",
                    "science"),
    "Results": ("extract_results", "Extract the results of the selected papers.", "query_stats"),
    "Compare": ("compare_papers", "Compare the selected papers.", "compare_arrows"),
    "Research gaps": ("identify_research_gaps", "What research gaps remain in these papers?",
                      "lightbulb"),
    "Critique": ("review_paper", "Critique the design of the selected papers.", "rate_review"),
    "Literature review": ("generate_literature_review", "Write a short literature review.",
                          "menu_book"),
}
SAMPLE_QUESTIONS = [
    "What was the test AUC of the DenseNet-121?",
    "How were images split into training and test sets in each study?",
    "What Dice score did the 3D U-Net reach on the external center?",
    "Which limitations could inflate the reported accuracy?",
]
GENERIC_QUESTIONS = [
    "What data and sample size were used?",
    "What limitations do the authors report?",
]


def _ask(question: str, task: str | None = None) -> None:
    store = state.corpus()
    selected = [d for d in st.session_state.selected if d in store.documents]
    history = [
        {"role": "user", "content": m["content"], "sources": m.get("sources", []),
         "focus": m.get("focus", [])}
        for m in st.session_state.messages if m["role"] == "user"
    ]
    records = [r.as_evidence() for r in st.session_state.records]
    holder = st.empty()  # the progress card is removed once the answer is in the conversation
    with holder.container(), st.status("Agent working…", expanded=True) as status:
        live = st.empty()

        def show_progress(events: list[dict]) -> None:
            live.html(components.activity(events))
            status.update(label=f"{events[-1]['step']}…" if events else "Agent working…")

        try:
            result = state.agent().run(question, selected, history, task, records, show_progress)
            status.update(label="Done", state="complete", expanded=False)
        except Exception as exc:  # never show a traceback; keep the session usable
            logging.getLogger(__name__).warning("Request failed: %s", type(exc).__name__)
            status.update(label="Failed", state="error", expanded=False)
            result = {"answer": Answer(outcome="error", message="The request failed. Your papers "
                                       "are still loaded; try again or rephrase."),
                      "events": [], "selected_ids": selected, "model_calls": 0, "tokens": 0,
                      "retries": 0}
    holder.empty()
    sources = selected + [r.doc_id for r in records]
    st.session_state.messages += [
        {"role": "user", "content": question, "sources": sources,
         "focus": result["selected_ids"]},
        {"role": "assistant", "content": "", "answer": result["answer"], "events": result["events"],
         "question": question, "task": task, "sources": sources,
         "usage": (result["model_calls"], result["tokens"], result["retries"])},
    ]


def _regenerate() -> None:
    messages = st.session_state.messages
    if messages and messages[-1]["role"] == "assistant":
        last = messages.pop()
        messages.pop()
        st.session_state.pending = (last["question"], last["task"])


def _clear() -> None:
    st.session_state.messages = []


def _queue(question: str, task: str | None = None) -> None:
    st.session_state.pending = (question, task)


def _upload() -> None:
    """Runs as a callback so the selection can change before the sidebar is drawn."""
    files = st.session_state.get(st.session_state.upload_key) or []
    with st.spinner("Reading and indexing…"):
        state.add_files([(f.name, f.getvalue()) for f in files])
    st.session_state.upload_key += "x"


def _save_consent() -> None:
    st.session_state.consent = st.session_state.consent_box


def _model_controls() -> None:
    if not get_secret("GROQ_API_KEY"):
        st.info(
            "No GROQ_API_KEY is set, so no answers are generated. Search, evidence passages, "
            "Compare and exports still work. Add the key to your environment or "
            "`.streamlit/secrets.toml` to enable generated answers."
        )
        return
    # Widget state is discarded when another view is shown, so consent is kept separately.
    st.checkbox(
        "Send my questions and selected passages to Groq to generate answers",
        value=st.session_state.consent, key="consent_box", on_change=_save_consent,
        help=common.DISCLOSURE,
    )
    st.caption(common.DISCLOSURE)


def _drop_zone(store) -> None:
    st.file_uploader(
        "Upload research papers (PDF)", type="pdf", accept_multiple_files=True,
        key=st.session_state.upload_key, on_change=_upload, label_visibility="collapsed")
    st.caption(f"English, text-based PDFs · up to {store.settings.max_file_mb} MB each · "
               f"up to {store.settings.max_files} files per session")


def _sample_button() -> None:
    st.button("Try Sample Papers", type="primary", on_click=state.load_samples,
              width="stretch", icon=":material/play_arrow:",
              help="Three short fictional teaching documents, not publications.")


def _capacity_choice() -> None:
    common.show_notices()
    if st.session_state.overflow:
        left, right = st.columns(2)
        left.button(f"Replace current papers with these {len(st.session_state.overflow)}",
                    on_click=state.replace_documents, width="stretch")
        right.button("Keep current papers", on_click=state.cancel_replace, width="stretch")


def _landing(store) -> None:
    st.html(components.hero())
    drop, sample = st.columns([3, 2], vertical_alignment="center")
    with drop:
        _drop_zone(store)
    with sample.container(key="card_sample"):
        st.markdown("**No PDFs at hand?**")
        st.caption("Explore three fictional teaching papers. Their numbers are invented.")
        _sample_button()
    _capacity_choice()
    st.html(components.capability_cards())


def _status_row(store) -> str:
    model, _, model_led = common.model_status()
    search, _, search_led = common.retrieval_status()
    tone = {"ok": "success", "wait": "warning", "": "neutral"}
    chosen = len([d for d in st.session_state.selected if d in store.documents])
    return components.row(
        components.pill(f"{chosen} of {len(store.documents)} papers in use", "info", "file"),
        components.pill(model, tone[model_led], "cpu"),
        components.pill(search, tone[search_led], "search"))


def _conversation(messages: list[dict]) -> None:
    for index, message in enumerate(messages):
        role = message["role"]
        avatar = ":material/person:" if role == "user" else str(common.ICON)
        with st.container(key=f"{role}_{index}"), st.chat_message(role, avatar=avatar):
            if role == "user":
                st.markdown(md_escape(message["content"]))
            elif message.get("stale"):
                st.caption("Removed because a source this answer used was removed.")
            else:
                common.render_answer(message["answer"], message["events"], str(index))
                calls, tokens, retries = message["usage"]
                st.caption(f"Model calls: {calls} · tokens: {tokens} · retrieval retries: "
                           f"{retries}")
                with st.expander("Copy text", icon=":material/content_copy:"):
                    st.code(answer_to_markdown(message["answer"]), language="markdown",
                            wrap_lines=True)
    if messages:
        a, b, c = st.columns(3)
        a.button("Regenerate", on_click=_regenerate, width="stretch", icon=":material/refresh:")
        b.button("Clear conversation", on_click=_clear, width="stretch",
                 icon=":material/delete_sweep:")
        c.download_button("Download Markdown", conversation_to_markdown(messages),
                          "citeluma-conversation.md", "text/markdown", width="stretch",
                          icon=":material/download:")


def render() -> None:
    store = state.corpus()
    if not store.documents and not st.session_state.records:
        _landing(store)
        return
    st.html(components.page_header(
        "Workspace", "Ask questions of your papers and check every answer against its page."))
    st.html(_status_row(store))
    with st.expander("Add papers", icon=":material/upload_file:", expanded=False):
        _drop_zone(store)
        _sample_button()
    _capacity_choice()
    if any(d.filename.startswith("fictional_") for d in store.documents.values()):
        st.caption("Sample papers are fictional teaching documents. Their numbers are invented.")
    _model_controls()
    if st.session_state.records:
        st.caption(f"{len(st.session_state.records)} discovery record(s) included at abstract or "
                   "metadata level only.")
        st.button("Clear discovery records", on_click=state.clear_records)

    with st.container(key="shortcuts"):
        columns = st.columns(4)
        for index, (label, (task, prompt, glyph)) in enumerate(SHORTCUTS.items()):
            columns[index % 4].button(label, key=f"short_{task}", on_click=_queue,
                                      args=(prompt, task), width="stretch",
                                      icon=f":material/{glyph}:")
    samples = all(d.filename.startswith("fictional_") for d in store.documents.values())
    with st.expander("Suggested questions", icon=":material/help:",
                     expanded=not st.session_state.messages):
        for index, question in enumerate(SAMPLE_QUESTIONS if samples else GENERIC_QUESTIONS):
            st.button(question, key=f"suggest_{index}", on_click=_queue, args=(question,))

    pending = st.session_state.pop("pending", None)
    typed = st.chat_input("Ask about the selected papers",
                          max_chars=store.settings.max_question_chars)
    if typed:
        pending = (typed, None)
    if pending:
        _ask(*pending)
    if not st.session_state.messages:
        st.html(components.empty_state(
            "Ask a question below or pick a research shortcut. Answers cite the page they use."))
    _conversation(st.session_state.messages)
