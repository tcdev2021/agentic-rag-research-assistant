"""Citeluma: run with `streamlit run app.py`."""

from __future__ import annotations

import importlib

import streamlit as st

from src.config import ROOT
from src.ui import loader

st.set_page_config(page_title="Citeluma", page_icon=str(ROOT / "assets" / "icon.svg"),
                   layout="wide", initial_sidebar_state="auto")

# The first run of a session sends this screen before anything heavy is imported. Later reruns
# (every click) skip it.
first_run = "pages" not in st.session_state
boot = st.empty()
if first_run:
    boot.html(loader.boot_screen())

from src.ui import common, state, theme  # noqa: E402  (deliberately after the boot screen)

theme.apply()
st.logo(str(common.LOGO), size="large", icon_image=str(common.ICON))
state.init()
# Keep the selection when switching views.
st.session_state.selected = [d for d in st.session_state.selected if d in state.corpus().documents]


def _view(name: str):
    """A page that imports its module only when it is opened."""
    def run() -> None:
        importlib.import_module(f"src.ui.{name}").render()

    run.__name__ = name
    return run


pages = {
    "workspace": st.Page(_view("workspace"), title="Workspace", url_path="workspace",
                         default=True, icon=":material/forum:"),
    "discover": st.Page(_view("discover"), title="Discover", url_path="discover",
                        icon=":material/travel_explore:"),
    "compare": st.Page(_view("compare"), title="Compare", url_path="compare",
                       icon=":material/compare_arrows:"),
    "evaluation": st.Page(_view("evaluation"), title="Evaluation", url_path="evaluation",
                          icon=":material/monitoring:"),
    "about": st.Page(_view("about"), title="About", url_path="about", icon=":material/info:"),
}
st.session_state.pages = pages
page = st.navigation(list(pages.values()), position="sidebar")
common.sidebar()
boot.empty()
if first_run:  # after the page is on screen: start the model load without delaying it
    cfg = state.settings()
    if not cfg.keyword_only:
        state.warm_embedder(cfg.embedding_model, cfg.embedding_revision)
page.run()
