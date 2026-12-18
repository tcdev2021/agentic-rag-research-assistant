"""Table layouts common in two-column and conference papers, built as generated PDFs."""

from __future__ import annotations

import io

import pytest
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

from src.agent.tables import lookup
from src.config import Settings
from src.retrieval.index import Corpus

BODY = "This paragraph describes the experiments in ordinary running prose for the reader. "


def _page(title: str, blocks: list[tuple[int, int, str]]) -> bytes:
    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=A4, invariant=1)
    pdf.setFont("Helvetica-Bold", 18)
    pdf.drawString(60, 800, title)
    pdf.setFont("Times-Roman", 9)
    for x, y, text in blocks:
        pdf.drawString(x, y, text)
    for i in range(14):
        pdf.drawString(60, 300 - 12 * i, BODY)
    pdf.save()
    return buffer.getvalue()


def _row(y: int, cells: list[str], xs: tuple[int, ...]) -> list[tuple[int, int, str]]:
    return [(x, y, c) for x, c in zip(xs, cells, strict=True)]


def _side_by_side() -> bytes:
    left, right, low = (60, 120, 170, 220), (340, 400, 440, 480), (150, 230, 300, 370)
    blocks = [(60, 700, "Table 1: Folds of the first study (IoU)."),
              (340, 700, "Table 2: Effect of slices (IoU).")]
    blocks += _row(684, ["test", "3D", "3D", "2D"], left)
    blocks += _row(673, ["slices", "w/o BN", "with BN", "with BN"], left)
    blocks += _row(662, ["subset 1", "0.111", "0.222", "0.333"], left)
    blocks += _row(651, ["subset 2", "0.444", "0.555", "0.666"], left)
    blocks += _row(684, ["GT", "IoU", "IoU", "IoU"], right)
    blocks += _row(673, ["slices", "S1", "S2", "S3"], right)
    blocks += _row(662, ["1,1,1", "0.121", "0.232", "0.343"], right)
    blocks += _row(651, ["2,2,1", "0.454", "0.565", "0.676"], right)
    blocks += [(60, 610, "Table 3: Cross validation on whole volumes of the second setup (IoU).")]
    blocks += _row(594, ["test", "3D", "3D", "2D"], low)
    blocks += _row(583, ["volume", "w/o BN", "with BN", "with BN"], low)
    blocks += _row(572, ["1", "0.701", "0.702", "0.703"], low)
    blocks += _row(561, ["2", "0.801", "0.802", "0.803"], low)
    return _page("Volume Networks: Sparse Labels", blocks)


def _ranked() -> bytes:
    xs = (60, 100, 200, 300)
    blocks = [(60, 700, "Table 1. Ranking on the segmentation challenge.")]
    blocks += _row(684, ["Rank", "Group name", "Warping Error", "Rand Error"], xs)
    blocks += _row(670, ["1.", "flat-net", "0.0003", "0.0400"], xs)
    blocks += _row(658, ["2.", "other-team", "0.0005", "0.0600"], xs)
    return _page("Flat-Net: Images", blocks)


@pytest.fixture(scope="module")
def corpus() -> Corpus:
    store = Corpus(Settings())
    store.add(_side_by_side(), "volume.pdf")
    store.add(_ranked(), "flat.pdf")
    return store


def ask(store: Corpus, question: str) -> list[str]:
    answer = lookup(question, store.documents, list(store.documents))
    return [c.text for c in answer.claims] if answer else []


def test_side_by_side_tables_and_two_line_headers_are_read_separately(corpus):
    tables = next(d for d in corpus.documents.values() if d.filename == "volume.pdf")
    headers = {t.caption[:7]: t.rows[0] for t in tables.captioned_tables}
    assert headers["Table 1"] == ["test slices", "3D w/o BN", "3D with BN", "2D with BN"]
    assert headers["Table 3"] == ["test volume", "3D w/o BN", "3D with BN", "2D with BN"]
    assert headers["Table 2"] == ["GT slices", "IoU S1", "IoU S2", "IoU S3"]


@pytest.mark.parametrize(("question", "expected"), [
    ("What is the 3D with BN IoU for subset 2?", "subset 2 — 3D with BN: 0.555"),
    ("What is the 3D with BN IoU for test volume 2?", "2 — 3D with BN: 0.802"),
    ("What is the warping error of flat-net?", "flat-net — Warping Error: 0.0003"),
])
def test_cell_is_read_from_the_right_table(corpus, question, expected):
    assert ask(corpus, question) == [expected]


@pytest.mark.parametrize("question", [
    "What is the warping error of the 2D flat-net?",
    "What is the warping error of flat-net in Table 4?",
    "What is the warping error of Volume Networks flat-net?",
])
def test_unaccounted_qualifier_is_not_answered_from_a_table(corpus, question):
    assert ask(corpus, question) == []
