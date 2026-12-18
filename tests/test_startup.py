"""Startup stays light: the first screen needs no heavy import and no model load."""

import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from src.ui import loader, state

ROOT = Path(__file__).resolve().parent.parent
HEAVY = ("langgraph", "langchain_core", "torch", "sentence_transformers", "pandas", "faiss",
         "pdfplumber", "bm25s")


@pytest.fixture(autouse=True)
def fresh_model_slot():
    state._embedder_slot.clear()
    yield
    state._embedder_slot.clear()


def test_first_screen_modules_do_not_import_heavy_libraries():
    code = ("import sys; import src.ui.loader, src.ui.common, src.ui.state, src.ui.theme; "
            f"print([m for m in {HEAVY!r} if m in sys.modules])")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True,
                         check=True).stdout.strip()
    assert out == "[]"


def test_boot_screen_has_logo_text_and_safe_css():
    html = loader.boot_screen()
    assert "Loading Citeluma" in html and "data:image/svg+xml;base64," in html
    assert "prefers-reduced-motion" in html
    css = html.split("</style>")[0]
    assert "<" not in css.removeprefix("<style>")  # Streamlit empties a style block with "<"


def test_session_init_does_not_load_or_wait_for_the_model(monkeypatch):
    state._embedder_slot.clear()
    monkeypatch.setattr(state, "load_embedder", lambda *a: (None, "x"))
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not app.exception
    assert app.session_state["corpus"].embedder is None


def test_warm_up_runs_once_in_the_background_and_sessions_share_it(monkeypatch):
    started, release = [], threading.Event()

    class Fake:
        name, max_tokens = "fake", 512

    def slow_load(name, revision):
        started.append(name)
        release.wait(5)
        return Fake(), ""

    monkeypatch.setattr(state, "load_embedder", slow_load)
    name, revision = "test-model-startup", "r1"
    slot = state._embedder_slot.__wrapped__(name, revision)
    monkeypatch.setattr(state, "_embedder_slot", lambda n, r: slot)
    t0 = time.monotonic()
    state.warm_embedder(name, revision)
    state.warm_embedder(name, revision)  # a second call must not start a second load
    assert time.monotonic() - t0 < 0.5, "warm_embedder must not wait for the model"
    time.sleep(0.1)
    assert started == [name]
    release.set()
    slot["thread"].join(5)
    assert isinstance(slot["embedder"], Fake)
    state.warm_embedder(name, revision)
    assert started == [name]


def test_failed_load_is_retried_only_after_the_delay(monkeypatch):
    attempts = []
    monkeypatch.setattr(state, "load_embedder", lambda *a: attempts.append(1) or (None, "down"))
    slot = state._embedder_slot.__wrapped__("m", "r")
    monkeypatch.setattr(state, "_embedder_slot", lambda n, r: slot)
    state.warm_embedder("m", "r")
    slot["thread"].join(5)
    state.warm_embedder("m", "r")
    assert len(attempts) == 1
    slot["failed_at"] -= state.EMBEDDER_RETRY_S + 1
    state.warm_embedder("m", "r")
    slot["thread"].join(5)
    assert len(attempts) == 2


def test_first_use_attaches_the_shared_model_before_indexing(monkeypatch):
    from conftest import FakeEmbedder

    fake = FakeEmbedder()
    monkeypatch.setattr(state, "load_embedder", lambda *a: (fake, ""))
    monkeypatch.setenv("CITELUMA_KEYWORD_ONLY", "0")
    state._embedder_slot.clear()

    def script(root: str):
        import sys

        sys.path.insert(0, root)
        from src.ui import state

        state.init()
        state.load_samples()

    app = AppTest.from_function(script, args=(str(ROOT),), default_timeout=90).run()
    assert not app.exception
    store = app.session_state["corpus"]
    assert store.embedder is fake and store.documents and store._vectors
