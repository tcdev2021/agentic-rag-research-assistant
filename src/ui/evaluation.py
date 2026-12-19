"""Evaluation view: displays saved research benchmark artifacts and never runs them."""

from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

from src.config import ROOT
from src.security import md_escape
from src.ui import components

RESULTS = ROOT / "evaluation" / "results"
QUALITY = {  # metric key -> label, higher is better, between 0 and 1
    "recall_at_5": "Recall@5", "mrr": "MRR", "all_facts": "All facts found",
    "all_facts_multipart": "All facts found (multi-part questions)",
    "precision_at_5": "Precision@5",
}
HEADLINE = ("recall_at_5", "mrr", "all_facts")


def load_artifacts(folder: Path = RESULTS) -> tuple[list[dict], list[str]]:
    """Return valid research artifacts and the names of files that were skipped."""
    valid, skipped = [], []
    for path in sorted(folder.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if data.get("kind") != "research" or not isinstance(data.get("systems"), dict):
                raise ValueError("not a research artifact")
            valid.append(data)
        except (ValueError, OSError, AttributeError):
            skipped.append(path.name)
    return valid, skipped


def _metrics(system: dict) -> dict:
    return system.get("metrics", {})


def _best(systems: dict, key: str) -> tuple[str, float] | None:
    scored = [(name, _metrics(s)[key]) for name, s in systems.items()
              if isinstance(_metrics(s).get(key), int | float)]
    return max(scored, key=lambda item: item[1]) if scored else None


def _summary(systems: dict) -> str:
    cards = []
    questions = max((_metrics(s).get("questions", 0) for s in systems.values()), default=0)
    if questions:
        cards.append(components.metric_card("Scored questions", str(questions),
                                            f"{len(systems)} configurations"))
    for key in HEADLINE:
        if best := _best(systems, key):
            cards.append(components.metric_card(f"Best {QUALITY[key]}", f"{best[1]:.3f}", best[0]))
    return components.metric_grid(cards)


def _charts(systems: dict) -> None:
    keys = [k for k in QUALITY if any(k in _metrics(s) for s in systems.values())]
    columns = st.columns(2)
    for index, key in enumerate(keys):
        rows = [(name, float(_metrics(s)[key]), f"{_metrics(s)[key]:.3f}")
                for name, s in systems.items() if isinstance(_metrics(s).get(key), int | float)]
        columns[index % 2].html(components.bar_chart(QUALITY[key], rows))


def render() -> None:
    artifacts, skipped = load_artifacts()
    st.html(components.page_header(
        "Evaluation", "Saved retrieval benchmarks. Nothing is computed on this page.",
        components.pill(f"{len(artifacts)} saved runs", "info", "layers")))
    if skipped:
        st.warning(md_escape(f"Skipped unreadable or non-research files: {', '.join(skipped)}"))
    if not artifacts:
        st.info("Evaluation is pending. No research benchmark has been run, so there are no "
                "performance figures to report.")
        st.markdown(
            "**Planned method.** About 60 manually verified questions over 10 to 15 permitted "
            "papers, comparing the same model without retrieval, standard dense RAG and agentic "
            "hybrid RAG, plus a MiniLM embedding baseline. See `evaluation/README.md`."
        )
        st.caption("The small fixture set in the repository checks that the software behaves as "
                   "intended. It is not evidence of research performance.")
        return
    for data in artifacts:
        systems = data["systems"]
        st.subheader(md_escape(str(data.get("title", "Saved run"))))
        st.caption(md_escape(f"Run {data.get('run_date', 'undated')}. Only what is listed here "
                             "was measured."))
        st.html(_summary(systems))
        _charts(systems)
        with st.expander("All metrics", icon=":material/table:"):
            import pandas as pd

            st.dataframe(pd.DataFrame({name: _metrics(system) for name, system in systems.items()}))
            st.caption("Blank cells are missing or inapplicable values. Latency is in seconds.")
        with st.expander("Configuration", icon=":material/settings:"):
            st.json(data.get("config", {}), expanded=False)
        for name, system in systems.items():
            failures = system.get("failures", [])
            with st.expander(md_escape(f"{name}: failures ({len(failures)})"),
                             icon=":material/bug_report:"):
                st.json(failures)
        st.markdown("**Limitations**")
        limits = data.get("limitations", ["Not recorded."])
        st.html(components.note(" ".join(str(item) for item in limits)))
