"""Streamlit startup and the sample workflow, without keys or a downloaded model."""

import pytest
from streamlit.testing.v1 import AppTest

from src.config import ROOT


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setenv("CITELUMA_KEYWORD_ONLY", "1")
    for name in ("GROQ_API_KEY", "OPENALEX_API_KEY", "CITELUMA_REPOSITORY_URL"):
        monkeypatch.delenv(name, raising=False)


def start() -> AppTest:
    return AppTest.from_file(str(ROOT / "app.py"), default_timeout=90).run()


def button(app: AppTest, label: str):
    return next(b for b in app.button if b.label == label)


def test_sample_workflow_remove_and_reset():
    app = start()
    assert not app.exception
    button(app, "Try Sample Papers").click().run()
    assert not app.exception and len(app.session_state.selected) == 3
    app.chat_input[0].set_value("What was the test AUC of the DenseNet-121?").run()
    assert not app.exception and len(app.chat_message) == 2
    assert app.session_state.messages[-1]["answer"].outcome == "evidence_only"
    button(app, "Regenerate").click().run()
    assert len(app.chat_message) == 2
    button(app, "Remove").click().run()
    assert not app.exception and len(app.session_state.selected) == 2
    assert app.session_state.messages[-1]["answer"] is None
    button(app, "Clear conversation").click().run()
    assert len(app.chat_message) == 0
    button(app, "Reset session").click().run()
    assert not app.exception and app.session_state.corpus.documents == {}


def test_sessions_do_not_share_documents():
    first, second = start(), start()
    button(first, "Try Sample Papers").click().run()
    second.run()
    assert len(first.session_state.corpus.documents) == 3
    assert second.session_state.corpus.documents == {}


@pytest.mark.parametrize("view", ["discover", "compare", "evaluation", "about"])
def test_views_render(view):
    def script(root: str, name: str):
        import importlib
        import sys

        sys.path.insert(0, root)
        from src.ui import state

        state.init()
        state.load_samples()
        importlib.import_module(f"src.ui.{name}").render()

    app = AppTest.from_function(script, args=(str(ROOT), view), default_timeout=90).run()
    assert not app.exception
    if view == "compare":
        button(app, "Build comparison").click().run()
        assert not app.exception
        assert sum("cl-compare" in str(h.value) for h in app.get("html")) == 1
        picker = app.multiselect(key="compare_fields")
        assert len(picker.value) >= 6
        picker.set_value(picker.value[:2]).run()
        assert not app.exception
        rows = "".join(str(h.value) for h in app.get("html") if "cl-compare" in str(h.value))
        assert rows.count('<th scope="row">') == 2
    if view == "evaluation":
        assert [s.value for s in app.subheader] == [
            "Hybrid retrieval on the held-out split",
            "Retrieval only, dev questions", "Retrieval only, heldout questions"]


def test_consent_survives_switching_views(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "not-a-real-key")

    def script(root: str):
        import sys

        sys.path.insert(0, root)
        import streamlit as st

        from src.ui import about, state, workspace

        state.init()
        state.load_samples()
        about.render() if st.session_state.get("other_view") else workspace.render()

    app = AppTest.from_function(script, args=(str(ROOT),), default_timeout=90).run()
    app.checkbox[0].check().run()
    app.session_state["other_view"] = True
    app.run()
    app.session_state["other_view"] = False
    app.run()
    assert app.session_state.consent and app.checkbox[0].value


def test_evaluation_says_pending_without_saved_results(tmp_path):
    def script(root: str, folder: str):
        import sys
        from pathlib import Path

        sys.path.insert(0, root)
        from src.ui import evaluation

        evaluation.RESULTS = Path(folder)
        original = evaluation.load_artifacts
        evaluation.load_artifacts = lambda: original(Path(folder))
        try:
            evaluation.render()
        finally:
            evaluation.load_artifacts = original

    app = AppTest.from_function(script, args=(str(ROOT), str(tmp_path)), default_timeout=90).run()
    assert not app.exception and "pending" in app.info[0].value
