from src.documents.chunker import approx_tokens
from src.retrieval.compare import NOT_FOUND, comparability_caveats, comparison_table
from src.retrieval.embedder import SentenceEmbedder, load_embedder
from src.retrieval.index import Corpus, bm25_rank, rrf
from tests.conftest import BODY, FakeEmbedder, doc_id, make_pdf


def test_rrf_rewards_agreement():
    ranked = rrf([["a", "b", "c"], ["b", "d"]], k=60)
    assert ranked[0][0] == "b"
    assert ranked[0][1] == 1 / 62 + 1 / 61


def test_bm25_edge_cases():
    assert bm25_rank("anything", [], 5) == []
    assert bm25_rank("zebra", ["a cat", "a dog"], 5) == []
    assert bm25_rank("the of", ["a cat"], 5) == []
    assert bm25_rank("radiograph", ["one radiograph"], 5) == [0]


def test_selection_is_applied_before_ranking(corpus):
    mri = doc_id(corpus, "mri")
    other = doc_id(corpus, "image_split")
    hits = corpus.search("Dice score external center", [other])
    assert hits and {h.chunk.doc_id for h in hits} == {other}
    assert corpus.search("Dice score external center", [mri])[0].chunk.doc_id == mri
    assert corpus.search("Dice", []) == []


def test_dense_path_limits_and_balance(settings, sample_files):
    store = Corpus(settings, FakeEmbedder())
    for name, data in sample_files:
        store.add(data, name)
    ids = list(store.documents)
    hits = store.search("patients split training test", ids, 99)
    assert len(hits) <= 8 and hits[0].dense_rank is not None
    balanced = store.balanced_search("results", ids, 2)
    assert {h.chunk.doc_id for h in balanced[:3]} == set(ids)


def test_small_corpus_and_zero_keyword_match(settings):
    store = Corpus(settings, FakeEmbedder())
    assert store.search("x y", ["nothing"]) == []
    document = store.add(make_pdf([BODY]), "one.pdf")
    hits = store.search("zzzz qqqq", [document.doc_id])
    assert len(hits) == 1 and hits[0].keyword_rank is None
    keyword = Corpus(settings)
    document = keyword.add(make_pdf([BODY]), "one.pdf")
    assert keyword.search("zzzz", [document.doc_id]) == []


def test_facets_report_missing(corpus):
    ids = list(corpus.documents)
    _, missing = corpus.facet_search({"Genomics": ("genome sequencing variant", ())}, ids)
    assert set(missing) == set(ids)


def test_removal(corpus):
    ids = list(corpus.documents)
    corpus.remove(ids[0])
    assert all(h.chunk.doc_id != ids[0] for h in corpus.search("patients", ids))
    corpus.clear()
    assert corpus.documents == {} and corpus.search("patients", ids) == []


def test_comparison_uses_sentences_and_flags_differences(corpus):
    ids = list(corpus.documents)
    table = comparison_table(corpus, ids)
    a = doc_id(corpus, "patient_split")
    assert "split by patient" in table["Split"][a].text and table["Split"][a].page == 1
    assert table["Study design"][doc_id(corpus, "image_split")].text == NOT_FOUND
    assert any("Split is described differently" in c for c in comparability_caveats(table))


def test_missing_model_falls_back(monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    embedder, reason = load_embedder("no-such-org/no-such-model")
    assert embedder is None and "could not be loaded" in reason


def test_real_sentence_transformer_integration(tmp_path, settings):
    """A tiny random BERT built locally exercises the real library calls."""
    from sentence_transformers import SentenceTransformer
    from sentence_transformers.sentence_transformer.modules import Pooling, Transformer
    from transformers import BertConfig, BertModel, BertTokenizerFast

    words = "[PAD] [UNK] [CLS] [SEP] [MASK] the patients model accuracy images split . ,".split()
    words += list("abcdefghijklmnopqrstuvwxyz0123456789")
    (tmp_path / "vocab.txt").write_text("\n".join(words))
    BertTokenizerFast(vocab_file=str(tmp_path / "vocab.txt")).save_pretrained(tmp_path / "bert")
    config = BertConfig(vocab_size=len(words), hidden_size=16, num_hidden_layers=1,
                        num_attention_heads=2, intermediate_size=16, max_position_embeddings=512)
    BertModel(config).save_pretrained(tmp_path / "bert")
    transformer = Transformer(str(tmp_path / "bert"))
    SentenceTransformer(modules=[transformer, Pooling(16)]).save(str(tmp_path / "st"))

    embedder = SentenceEmbedder(str(tmp_path / "st"))
    assert embedder.count_tokens("the model") == 4  # includes [CLS] and [SEP]
    assert abs(float((embedder.encode_query("accuracy") ** 2).sum()) - 1) < 1e-5
    store = Corpus(settings, embedder)
    document = store.add(make_pdf([BODY * 6]), "a.pdf")
    assert all(c.token_count <= min(350, embedder.max_tokens) for c in document.chunks)
    assert store.search("accuracy", [document.doc_id])[0].similarity is not None
    assert approx_tokens("the model") >= 2
