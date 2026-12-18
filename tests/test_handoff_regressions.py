"""Regression tests for the failures reported against the live application."""

import io
import itertools
import re

import pytest
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from streamlit.testing.v1 import AppTest

from src.agent.coverage import needs_for, unaddressed
from src.agent.evidence import mixes_metrics, numbers, verify_claim
from src.agent.graph import ResearchAgent
from src.agent.routing import (
    resolve_follow_up,
    resolve_reference,
    wants_external,
)
from src.config import ROOT, Settings
from src.models.schemas import Claim, DraftClaim, Evidence
from src.retrieval.index import Corpus
from src.retrieval.query import split_question
from tests.conftest import BODY, FakeProvider

QUESTION = (
    "How many parameters does the Volume-Net architecture have in total, and how many tadpole "
    "kidney samples were used in the study? Provide supporting citations."
)
FILLER = (
    "Readers can find further description of the experimental arrangement in this section. "
    "The authors discuss related designs and the practical choices that shaped their work."
)
PARAMETERS = "The architecture has 20481234 parameters in total."
SAMPLES = "We have four samples of tadpole kidney embryos at an early stage."


def paper(title: str, pages: list[str], table: list[list[str]] | None = None,
          caption: str = "") -> bytes:
    """A one-column PDF with a large title, ragged lines and an optional unruled table."""
    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=A4, invariant=1)
    for number, text in enumerate(pages):
        y = 800
        if number == 0:
            pdf.setFont("Helvetica-Bold", 18)
            pdf.drawString(40, y, title)
            y -= 30
        pdf.setFont("Times-Roman", 10)
        for line in re.findall(r".{1,88}(?:\s|$)", text):
            pdf.drawString(40, y, line.strip())
            y -= 13
        if table and number == 0:
            y -= 16
            pdf.drawString(40, y, caption)
            for row in table:
                y -= 14
                for x, cell in zip((40, 160, 260, 360, 460), row, strict=False):
                    pdf.drawString(x, y, cell)
        pdf.showPage()
    pdf.save()
    return buffer.getvalue()


def volume_paper() -> bytes:
    return paper("Volume-Net: Dense Volumes", [
        f"{BODY} {FILLER}", f"{FILLER} {FILLER}", f"{FILLER}",
        f"Network Architecture. {FILLER} {PARAMETERS} {FILLER} Data. {SAMPLES} {FILLER}",
    ])


def others() -> list[tuple[str, bytes]]:
    return [
        ("plain.pdf", paper("Slice-Net: Flat Images", [
            f"{BODY} The Slice-Net architecture has parameters and uses a momentum of 0.99. "
            f"{FILLER}", "Samples and architecture are described in general terms. " * 8])),
        ("gated.pdf", paper("Gated Volume-Net: Attention", [
            f"{BODY} Gated models add attention. The number of parameters is 640000 in total. "
            f"{FILLER}", "Parameters and samples of the architecture are discussed. " * 8])),
    ]


def library(order=(0, 1, 2)) -> Corpus:
    files = [("volume.pdf", volume_paper()), *others()]
    store = Corpus(Settings())
    for index in order:
        store.add(files[index][1], files[index][0])
    return store


def claim_from(fragment: str, text: str):
    """A scripted model reply that cites whichever supplied passage holds ``fragment``."""
    def reply(payload):
        item = next(e for e in payload["EVIDENCE"] if fragment in " ".join(e["text"].split()))
        return {"claims": [{"text": text, "evidence_ids": [item["id"]], "quote": text}]}
    return reply


def test_question_is_split_into_the_facts_it_asks_for():
    parts = split_question(QUESTION)
    assert len(parts) == 2 and "parameters" in parts[0] and "tadpole" in parts[1]
    assert split_question("How were training and test images split?") == [
        "How were training and test images split?"]


@pytest.mark.parametrize("order", list(itertools.permutations(range(3))))
def test_both_facts_are_retrieved_in_any_upload_order(order):
    store = library(order)
    state = ResearchAgent(store, None).run(QUESTION, list(store.documents))
    text = " ".join(" ".join(e.text.split()) for e in state["evidence"])
    assert PARAMETERS in text and SAMPLES in text


def test_clause_omitted_by_the_model_is_retried_and_filled():
    store = library()
    provider = FakeProvider([
        claim_from(SAMPLES, SAMPLES), claim_from(PARAMETERS, PARAMETERS)])
    state = ResearchAgent(store, provider).run(QUESTION, list(store.documents))
    answer = state["answer"]
    assert {c.text for c in answer.claims} == {SAMPLES, PARAMETERS}
    assert answer.outcome == "answered" and state["model_calls"] == 2
    assert "parameters" in provider.prompts[-1][1] and "Fill gaps" in str(state["events"])


def test_clause_that_stays_missing_is_reported_not_hidden():
    store = library()
    provider = FakeProvider([claim_from(SAMPLES, SAMPLES), {"claims": []}])
    state = ResearchAgent(store, provider).run(QUESTION, list(store.documents))
    answer = state["answer"]
    assert answer.outcome == "partial" and answer.diagnosis
    note = next(c for c in answer.caveats if c.startswith("Not answered"))
    assert "not verified as the answer" in note and "20481234" in note
    assert state["model_calls"] <= 4


def test_dropped_clause_in_a_model_tool_query_is_still_searched():
    store = library()
    provider = FakeProvider(tool_calls=[
        {"name": "search_documents", "args": {"query": "tadpole kidney samples"}}])
    question = "Could you tell me " + QUESTION[0].lower() + QUESTION[1:]
    state = ResearchAgent(store, provider).run(question, list(store.documents))
    assert PARAMETERS in " ".join(" ".join(e.text.split()) for e in state["evidence"])


def test_total_is_never_accepted_as_a_trainable_count():
    evidence = {"E1": Evidence(eid="E1", doc_id="d", source="s", text=PARAMETERS)}
    claim, _ = verify_claim(DraftClaim(
        text="The architecture has 20481234 trainable parameters.", evidence_ids=["E1"]),
        evidence, {"d"})
    assert claim.status == "insufficient"
    store = library()
    needs = needs_for(["How many trainable parameters does it have"], store.documents)
    total = Claim(text=PARAMETERS, kind="finding", status="supported")
    assert unaddressed(needs, [total]) == needs
    state = ResearchAgent(store, FakeProvider([claim_from(PARAMETERS, PARAMETERS), {}])).run(
        "How many trainable parameters does Volume-Net have?", list(store.documents))
    assert any('never use the word "trainable"' in c for c in state["answer"].caveats)


def test_spelled_numbers_match_digits_and_names_are_not_quantities():
    evidence = {"E1": Evidence(eid="E1", doc_id="d", source="s", text=SAMPLES)}
    claim, _ = verify_claim(DraftClaim(text="4 samples of tadpole kidney embryos were used.",
                                       evidence_ids=["E1"]), evidence, {"d"})
    assert claim.status != "insufficient"
    assert numbers("The 3D model, 2nd version") == []


@pytest.mark.parametrize("question", [
    "Find the momentum value in the original Slice-Net paper for batch size one.",
    "What momentum is used with a batch size of one?",
    "Look up the accuracy reported in this study.",
    "Get the sample size from the uploaded papers.",
    "What did the authors find in prior studies?",
    "What online augmentation is used?",
])
def test_local_questions_never_go_external(question):
    assert not wants_external(question)
    store = library()
    provider = FakeProvider(tool_calls=[
        {"name": "search_academic_papers", "args": {"query": "momentum"}}])
    state = ResearchAgent(store, provider).run(question, list(store.documents))
    assert state["answer"].outcome != "external_proposal"


@pytest.mark.parametrize("question", [
    "Find recent papers about organ segmentation.", "Search OpenAlex for attention gates.",
    "Look up 10.1000/xyz123", "Recommend more literature on this topic.",
])
def test_explicit_external_requests_are_recognised(question):
    assert wants_external(question)


ROWS = [
    ["Method (Split)", "Net (120/30)", "Gated Net (120/30)", "Net (30/120)", "Gated Net (30/120)"],
    ["Pancreas DSC", "0.814±0.116", "0.840±0.087", "0.741±0.137", "0.767±0.132"],
    ["Pancreas Recall", "0.806±0.126", "0.841±0.092", "0.743±0.179", "0.762±0.145"],
]


def ask_table(question: str, *tables: tuple[list[list[str]], str]):
    store = Corpus(Settings())
    for number, (rows, caption) in enumerate(tables):
        store.add(paper(f"Study {number}", [BODY], rows, caption), f"t{number}.pdf")
    return ResearchAgent(store, None).run(question, list(store.documents))["answer"]


def test_unruled_table_selects_model_and_split_with_uncertainty():
    table = (ROWS, "Table 1. Segmentation results.")
    answer = ask_table("What pancreas Dice did Gated Net reach with the 30/120 split?", table)
    assert [c.text for c in answer.claims] == ["Pancreas DSC — Gated Net (30/120): 0.767±0.132"]
    assert answer.claims[0].citations[0].page == 1
    assert "0.767" in answer.claims[0].citations[0].quote
    both = ask_table("What pancreas DSC did Gated Net achieve?", table)
    assert [c.text.split(": ")[-1] for c in both.claims] == ["0.840±0.087", "0.767±0.132"]


def test_reordered_columns_missing_cells_and_repeated_values():
    rows = [["Name", "Cells", "Nuclei"], ["alpha-net", "0.50", "0.50"], ["beta-net", "0.70", "-"]]
    table = (rows, "Table 2. Segmentation results (IoU).")
    answer = ask_table("What IoU did alpha-net score on Nuclei?", table)
    assert [c.text for c in answer.claims] == ["alpha-net — Nuclei: 0.50"]
    missing = ask_table("What IoU did beta-net score on Nuclei?", table)
    assert "not reported" in missing.claims[0].text
    every = ask_table("What IoU did beta-net score?", table)
    assert len(every.claims) == 2


def test_conflicting_table_values_are_both_shown():
    first = [["Name", "Cells"], ["alpha-net", "0.50"], ["beta-net", "0.70"]]
    second = [["Name", "Cells"], ["alpha-net", "0.55"], ["beta-net", "0.70"]]
    caption = "Table 1. Results (IoU)."
    answer = ask_table("What IoU did alpha-net score on Cells?",
                       (first, caption), (second, caption))
    assert answer.outcome == "partial" and len(answer.claims) == 2
    assert any("different values" in c for c in answer.caveats)


def test_reasoning_questions_are_not_answered_from_a_table():
    table = (ROWS, "Table 1. Segmentation results.")
    answer = ask_table("Why is the pancreas DSC of Gated Net higher than Net?", table)
    assert answer.outcome != "answered"


def test_unrelated_short_questions_stay_independent():
    history = [{"role": "user", "content": "Summarize Study C"}]
    assert resolve_follow_up("What is momentum?", history) == "What is momentum?"
    assert "Summarize Study C" in resolve_follow_up("And the limitations?", history)


def test_ordinal_follows_the_last_comparison_order():
    store = library()
    ids = list(store.documents)
    order = [ids[2], ids[0], ids[1]]
    history = [{"role": "user", "content": "Compare them", "sources": order, "focus": order}]
    chosen, problem = resolve_reference(
        "What did the second study report?", history, ids, store.documents)
    assert chosen == [ids[0]] and not problem
    state = ResearchAgent(store, None).run("What did the second study report?", ids, history)
    assert state["selected_ids"] == [ids[0]]


def test_ambiguous_reference_asks_which_paper():
    store = library()
    state = ResearchAgent(store, None).run(
        "What is the sample size of this paper?", list(store.documents))
    assert state["answer"].outcome == "clarify" and "Slice-Net" in state["answer"].message


@pytest.mark.parametrize("claim", [
    "A Dice of 0.91 proves this model is better than one with 80% sensitivity.",
    "The IoU result is higher than the accuracy, so model B is superior.",
])
def test_unlike_metrics_cannot_rank_models(claim):
    assert mixes_metrics(claim)
    assert not mixes_metrics("Dice 0.91 and accuracy 80% are not comparable, so neither is better.")


@pytest.mark.parametrize("text", [
    "SGD is inherently better than Adam.", "The model is clearly overfit.",
])
def test_unsupported_certainty_is_suppressed(text):
    evidence = {"E1": Evidence(eid="E1", doc_id="d", source="s",
                               text="SGD and Adam were used. Overfitting is a risk for the model.")}
    claim, _ = verify_claim(DraftClaim(text=text, kind="critique", evidence_ids=["E1"]),
                            evidence, {"d"})
    assert claim.status == "insufficient"


def test_review_content_is_checked_beyond_headings(corpus):
    bad = {"claims": [{"heading": h, "text": "Some text.", "kind": "critique",
                       "evidence_ids": ["E1"]} for h in
                      ("Gap 1 — Limitation", "Gap 1 — Question", "Gap 1 — Method",
                       "Gap 1 — Contribution")]}
    provider = FakeProvider([bad, bad])
    state = ResearchAgent(corpus, provider).run("Identify one research gap.",
                                                list(corpus.documents))
    notes = " ".join(state["answer"].caveats)
    assert "research question" in notes and "comparator" in notes
    assert "had these problems" in provider.prompts[1][1]


def test_over_capacity_upload_keeps_data_and_offers_replace(monkeypatch):
    monkeypatch.setenv("CITELUMA_KEYWORD_ONLY", "1")
    monkeypatch.setenv("CITELUMA_MAX_FILES", "4")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    def script(root: str):
        import sys

        sys.path.insert(0, root)
        import streamlit as st

        from src.ui import common, state, workspace
        from tests.conftest import BODY, make_pdf

        state.init()
        if "seeded" not in st.session_state:
            st.session_state.seeded = True
            state.add_files([(f"{i}.pdf", make_pdf([f"Paper {i}. {BODY}"])) for i in range(3)])
        common.sidebar()
        workspace.render()

    app = AppTest.from_function(script, args=(str(ROOT),), default_timeout=90).run()
    next(b for b in app.button if b.label == "Try Sample Papers").click().run()
    assert not app.exception and len(app.session_state.corpus.documents) == 3
    assert any("Nothing was added" in w.value for w in app.warning)
    next(b for b in app.button if b.label.startswith("Replace current")).click().run()
    assert not app.exception
    names = [d.filename for d in app.session_state.corpus.documents.values()]
    assert len(names) == 3 and all(n.startswith("fictional_") for n in names)


def test_error_from_a_reloaded_module_is_shown_without_a_traceback():
    def script(root: str):
        import sys

        sys.path.insert(0, root)
        import streamlit as st

        from src.ui import state

        state.init()

        class DocumentError(ValueError):  # same name, different class identity
            pass

        def fail(*args):
            raise DocumentError("A session holds at most 5 PDFs.")

        st.session_state.corpus.add = fail
        state.add_files([("x.pdf", b"%PDF-1.4 new")])
        st.text(str(st.session_state.notices))

    app = AppTest.from_function(script, args=(str(ROOT),), default_timeout=90).run()
    assert not app.exception and "at most 5" in app.text[0].value


def test_interpretations_need_relevant_evidence_but_may_judge_across_papers():
    one = {"E1": Evidence(eid="E1", doc_id="a", source="s", text="Images were split by patient.")}
    two = one | {"E2": Evidence(eid="E2", doc_id="b", source="t", text="Slices were split.")}
    stray = DraftClaim(text="Tariffs raise inflation.", kind="interpretation",
                       evidence_ids=["E1"])
    assert verify_claim(stray, one, {"a"})[0].status == "insufficient"
    judged = DraftClaim(text="The cohorts differ, so scores do not transfer.",
                        kind="interpretation", evidence_ids=["E1", "E2"])
    assert verify_claim(judged, two, {"a", "b"})[0].status == "interpretation"


def test_page_reference_request_preserves_table_lookup():
    answer = ask_table(
        "What pancreas Dice did Gated Net reach with the 30/120 split? "
        "Provide the exact values and supporting page reference.",
        (ROWS, "Table 1. Segmentation results."),
    )
    assert answer.outcome == "answered"
    assert "0.767" in answer.claims[0].text
    assert answer.claims[0].citations[0].page == 1
