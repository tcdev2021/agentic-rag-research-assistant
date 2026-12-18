import dataclasses

import pytest

from src.documents.chunker import approx_tokens, chunk_document
from src.documents.models import Document, DocumentError
from src.retrieval.index import Corpus
from tests.conftest import BODY, FakeEmbedder, make_pdf


def test_provenance_pages_and_offsets(corpus):
    for document in corpus.documents.values():
        assert document.page_count == 2 and document.year == 2025
        assert document.title.startswith("Teaching Study")
        for chunk in document.chunks:
            assert document.pages[chunk.page - 1][chunk.start:chunk.end] == chunk.text
            assert chunk.page in (1, 2) and chunk.token_count <= 350
        assert document.tables[2][0][0][0] in ("Model", "Metric")


def test_missing_metadata_is_not_invented(settings):
    document = Corpus(settings).add(make_pdf([BODY]), "plain.pdf")
    assert document.year is None
    assert "authors" not in document.provenance and document.authors == []


@pytest.mark.parametrize("data,reason", [
    (b"", "empty"),
    (b"hello world", "not a PDF"),
    (b"%PDF-1.7\ngarbage", "malformed|no extractable"),
    (make_pdf([BODY], encrypt="secret"), "encrypted"),
    (make_pdf(["", ""]), "Scanned"),
])
def test_rejections(settings, data, reason):
    with pytest.raises(DocumentError, match=reason):
        Corpus(settings).add(data, "bad.pdf")


def test_duplicate_and_limits(settings):
    store = Corpus(dataclasses.replace(settings, max_files=2, max_total_pages=3))
    store.add(make_pdf([BODY, BODY]), "a.pdf")
    with pytest.raises(DocumentError, match="duplicates"):
        store.add(make_pdf([BODY, BODY]), "copy.pdf")
    with pytest.raises(DocumentError, match="combined-page"):
        store.add(make_pdf([BODY + " x", BODY]), "b.pdf")
    store.add(make_pdf([BODY + " y"]), "c.pdf")
    with pytest.raises(DocumentError, match="at most 2"):
        store.add(make_pdf([BODY + " z"]), "d.pdf")
    with pytest.raises(DocumentError, match="larger than"):
        Corpus(dataclasses.replace(settings, max_file_mb=0)).add(make_pdf([BODY]), "big.pdf")


def test_parser_timeout_and_temp_cleanup(settings, tmp_path, monkeypatch):
    import tempfile

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    with pytest.raises(DocumentError, match="exceeded"):
        Corpus(dataclasses.replace(settings, parser_timeout_s=0)).add(make_pdf([BODY]), "s.pdf")
    Corpus(settings).add(make_pdf([BODY]), "ok.pdf")
    assert list(tmp_path.iterdir()) == []


def test_path_in_filename_is_dropped(settings):
    assert Corpus(settings).add(make_pdf([BODY]), "../../etc/x.pdf").filename == "x.pdf"


def test_chunk_overlap_and_long_sentences():
    page = " ".join(f"Sentence number {i} talks about radiographs." for i in range(200))
    page += " " + "word " * 900
    document = Document("d1", "x.pdf", "0", [page])
    chunks = chunk_document(document, approx_tokens, 100, 20)
    assert all(c.token_count <= 100 for c in chunks) and len(chunks) > 5
    assert chunks[1].start < chunks[0].end  # overlap
    assert chunks[-1].end >= len(page.rstrip()) - 1


def test_embedder_limit_forces_smaller_chunks(settings):
    class Small(FakeEmbedder):
        max_tokens = 60

    document = Corpus(settings, Small()).add(make_pdf([BODY * 4]), "a.pdf")
    assert all(c.token_count <= 52 for c in document.chunks)
