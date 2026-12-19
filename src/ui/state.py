"""Session state and shared resources. Only the embedding model and quotas are shared."""

from __future__ import annotations

import dataclasses
import logging
import threading
import time
import uuid
from typing import TYPE_CHECKING

import streamlit as st

from src.config import ROOT, Settings, get_secret
from src.discovery.http import ApiClient
from src.documents.models import Document
from src.documents.parser import file_digest, safe_filename
from src.models.provider import GroqProvider
from src.quota import Quota, QuotaExceeded, SessionCounter, SlidingWindow
from src.retrieval.embedder import load_embedder
from src.retrieval.index import Corpus

if TYPE_CHECKING:
    from src.agent.graph import ResearchAgent

EXAMPLES = ROOT / "examples"
EMBEDDER_RETRY_S = 600


@st.cache_resource
def _embedder_slot(name: str, revision: str) -> dict:
    return {"embedder": None, "reason": "", "failed_at": None, "thread": None,
            "lock": threading.Lock()}


def _load_into(slot: dict, name: str, revision: str) -> None:
    """Runs on a worker thread. It must not touch Streamlit."""
    embedder, reason = load_embedder(name, revision)
    with slot["lock"]:
        slot.update(embedder=embedder, reason=reason,
                    failed_at=None if embedder else time.monotonic())


def warm_embedder(name: str, revision: str) -> None:
    """Start loading the shared model in the background, once. Never blocks the page.

    A failed load is retried later rather than cached for good."""
    slot = _embedder_slot(name, revision)
    with slot["lock"]:
        running = slot["thread"] is not None and slot["thread"].is_alive()
        due = slot["failed_at"] is None or time.monotonic() - slot["failed_at"] > EMBEDDER_RETRY_S
        if slot["embedder"] is not None or running or not due:
            return
        slot["thread"] = threading.Thread(
            target=_load_into, args=(slot, name, revision), daemon=True, name="citeluma-embedder")
        slot["thread"].start()


def embedder_state(cfg: Settings) -> str:
    """off, loading, ready or failed, for the status panel."""
    if cfg.keyword_only:
        return "off"
    slot = _embedder_slot(cfg.embedding_model, cfg.embedding_revision)
    with slot["lock"]:
        if slot["embedder"] is not None:
            return "ready"
        thread = slot["thread"]
        if thread is not None and thread.is_alive():
            return "loading"
        return "failed" if slot["failed_at"] is not None else "loading"


def shared_embedder(name: str, revision: str):
    """The shared model. Waits if it is still loading; starts the load if nobody has."""
    slot = _embedder_slot(name, revision)
    warm_embedder(name, revision)
    thread = slot["thread"]
    if thread is not None and thread.is_alive():
        with st.spinner("Loading the local embedding model…"):
            thread.join()
    with slot["lock"]:
        return slot["embedder"], slot["reason"]


def attach_embedder() -> None:
    """Give this session's corpus the shared model before it first needs one.

    Only while the corpus is empty: papers already indexed without vectors stay keyword-only."""
    store, cfg = corpus(), settings()
    if cfg.keyword_only or store.embedder is not None or store.documents:
        return
    embedder, reason = shared_embedder(cfg.embedding_model, cfg.embedding_revision)
    store.embedder = embedder
    st.session_state.embedder_note = reason


@st.cache_resource
def app_quotas(model_minute: int, model_day: int, discovery_minute: int) -> dict[str, Quota]:
    return {
        "model": Quota(SlidingWindow(model_minute, 60), SlidingWindow(model_day, 86400),
                       label="shared model request"),
        "discovery": Quota(SlidingWindow(discovery_minute, 60), label="shared discovery request"),
    }


def settings() -> Settings:
    if "settings" not in st.session_state:
        st.session_state.settings = Settings.load()
    return st.session_state.settings


def init() -> None:
    """Create this session's private corpus, conversation and results."""
    if "corpus" in st.session_state:
        _migrate_reloaded()
        return
    cfg = settings()
    reason = "Keyword-only mode was selected in the configuration." if cfg.keyword_only else ""
    st.session_state.update(
        corpus=Corpus(cfg, None), embedder_note=reason, messages=[], selected=[],
        records=[], results=[], comparison=None, consent=False, notices=[], overflow=[],
        upload_key=uuid.uuid4().hex,
        model_counter=SessionCounter(cfg.session_model_requests, "model requests"),
        discovery_counter=SessionCounter(cfg.session_discovery_requests, "discovery requests"),
    )


def _migrate_reloaded() -> None:
    """After a code reload the session still holds objects of the old classes. Rebuild them."""
    old = st.session_state.corpus
    st.session_state.setdefault("overflow", [])
    if type(old) is Corpus:
        return
    fresh = Corpus(settings(), old.embedder)
    names = [f.name for f in dataclasses.fields(Document)]
    for doc_id, document in old.documents.items():
        fresh.documents[doc_id] = Document(
            **{n: getattr(document, n) for n in names if hasattr(document, n)})
    fresh._vectors = dict(old._vectors)
    st.session_state.corpus = fresh


def corpus() -> Corpus:
    return st.session_state.corpus


def charge(kind: str) -> None:
    """Count one external call against the session and application limits."""
    cfg = settings()
    st.session_state[f"{kind}_counter"].acquire()
    app_quotas(cfg.app_model_calls_per_minute, cfg.app_model_calls_per_day,
               cfg.app_discovery_calls_per_minute)[kind].acquire()


def provider() -> GroqProvider | None:
    """The model provider, only when a key exists and the user has agreed to send data."""
    key = get_secret("GROQ_API_KEY")
    if not key or not st.session_state.get("consent"):
        return None
    return GroqProvider(key, settings())


def agent() -> ResearchAgent:
    from src.agent.graph import ResearchAgent  # imported on first use: it loads LangGraph

    attach_embedder()
    if get_secret("GROQ_API_KEY"):
        reason = "Generated answers are off until you tick the box allowing data to go to Groq."
    else:
        reason = "No model API key is configured."
    return ResearchAgent(corpus(), provider(), charge=lambda: charge("model"),
                         no_model_reason=reason)


def api_client() -> ApiClient:
    def charge_discovery() -> None:
        try:
            charge("discovery")
        except QuotaExceeded as exc:
            from src.discovery.http import DiscoveryError

            raise DiscoveryError(str(exc)) from None

    return ApiClient(charge=charge_discovery)


def _add_to(store: Corpus, name: str, data: bytes) -> Document | None:
    """Add one file, turning every failure into a notice instead of a traceback."""
    try:
        return store.add(data, name)
    except ValueError as exc:  # DocumentError, even one raised by a reloaded module
        st.session_state.notices.append(("error", str(exc)))
    except Exception as exc:
        logging.getLogger(__name__).warning("PDF processing failed: %s", type(exc).__name__)
        st.session_state.notices.append(
            ("error", f"{safe_filename(name)} could not be processed."))
    return None


def add_files(files: list[tuple[str, bytes]]) -> None:
    """Check capacity first, then add and select the new PDFs."""
    attach_embedder()
    store = corpus()
    st.session_state.overflow = []
    known = {d.sha256 for d in store.documents.values()}
    new, notices = [], st.session_state.notices
    for name, data in files:
        digest = file_digest(data)
        if digest in known:
            notices.append(("info", f"{safe_filename(name)} is already loaded and was skipped."))
            continue
        known.add(digest)
        new.append((name, data))
    limit = store.settings.max_files
    if len(store.documents) + len(new) > limit:
        room = limit - len(store.documents)
        notices.append(("warning", (
            f"Nothing was added. A session holds {limit} PDFs, {len(store.documents)} are loaded "
            f"and this would add {len(new)} (room for {room}). Remove papers in the sidebar, "
            "choose fewer files, or replace the current set.")))
        if len(new) <= limit:
            st.session_state.overflow = new
        return
    for name, data in new:
        if document := _add_to(store, name, data):
            st.session_state.selected = st.session_state.selected + [document.doc_id]
            for warning in document.warnings:
                notices.append(("warning", f"{document.filename}: {warning}"))


def replace_documents() -> None:
    """Swap in the waiting files, but only if every one of them can be read."""
    files, st.session_state.overflow = st.session_state.overflow, []
    old = corpus()
    fresh = Corpus(old.settings, old.embedder)
    if not all([_add_to(fresh, name, data) for name, data in files]):
        st.session_state.notices.append(("warning", "The current papers were kept."))
        return
    removed = set(old.documents) - set(fresh.documents)
    st.session_state.corpus = fresh
    invalidate(removed)
    st.session_state.selected = list(fresh.documents)


def cancel_replace() -> None:
    st.session_state.overflow = []


def load_samples() -> None:
    add_files([(p.name, p.read_bytes()) for p in sorted(EXAMPLES.glob("*.pdf"))])


def invalidate(removed: set[str]) -> None:
    """Drop every derived result that used a removed source."""
    for message in st.session_state.messages:
        answer = message.get("answer")
        used = set(message.get("sources", [])) | (answer.doc_ids() if answer else set())
        if used & removed:
            message["answer"] = None
            message["events"] = []
            message["sources"] = []
            message["stale"] = True
    comparison = st.session_state.comparison
    if comparison and set(comparison["doc_ids"]) & removed:
        st.session_state.comparison = None
    st.session_state.selected = [d for d in st.session_state.selected if d not in removed]
    for key in list(st.session_state):
        if str(key).startswith("terms_"):
            del st.session_state[key]


def clear_records() -> None:
    """Deselect discovery records and drop results derived from them."""
    used = {record.as_evidence().doc_id for record in st.session_state.records}
    st.session_state.records = []
    invalidate(used)


def remove_document(doc_id: str) -> None:
    corpus().remove(doc_id)
    invalidate({doc_id})


def reset() -> None:
    """Release all user data held by this session. Quota counts are kept."""
    keep = {k: st.session_state[k] for k in ("model_counter", "discovery_counter")
            if k in st.session_state}
    if "corpus" in st.session_state:
        corpus().clear()
    st.session_state.clear()
    init()
    st.session_state.update(keep)
