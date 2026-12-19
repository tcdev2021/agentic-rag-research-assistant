"""Session-local corpus with hybrid dense and BM25 retrieval."""

from __future__ import annotations

import re
from dataclasses import dataclass, replace

import numpy as np

from src.config import Settings
from src.documents.chunker import HEADING, approx_tokens, chunk_document
from src.documents.models import Chunk, Document, DocumentError
from src.documents.parser import file_digest, parse_pdf, safe_filename
from src.retrieval.embedder import Embedder
from src.retrieval.query import split_question

SKIPPED_SECTIONS = {"References", "Bibliography"}


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float
    dense_rank: int | None = None
    keyword_rank: int | None = None
    similarity: float | None = None
    facets: tuple[str, ...] = ()
    anchor: int = 0  # offset in the chunk where the wanted section starts


def chunk_sections(chunk: Chunk) -> dict[str, int]:
    """Sections present in a chunk, with the offset at which each begins."""
    found = {chunk.section: 0}
    offset = 0
    for line in chunk.text.split("\n"):
        if match := HEADING.match(line):
            found[match.group(1).title()] = offset
        offset += len(line) + 1
    return found


def short_name(title: str) -> str:
    """The distinctive part of a title, such as "3D U-Net" in "3D U-Net: Learning ..."."""
    head = title.split(":")[0]
    return head if ":" in title and 3 <= len(head) <= 40 else ""


def _phrase(text: str) -> str:
    return " " + " ".join(re.findall(r"[a-z0-9]+", text.lower())) + " "


def named_documents(query: str, documents: dict[str, Document], doc_ids: list[str]) -> list[str]:
    """Selected papers whose short title appears in the query; the longest name wins."""
    wanted = _phrase(query)
    found = {d: _phrase(short_name(documents[d].label)) for d in doc_ids if d in documents}
    found = {d: n for d, n in found.items() if n.strip() and n in wanted}
    return [d for d, n in found.items()
            if not any(n != other and n in other for other in found.values())]


def rrf(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    """Reciprocal rank fusion; ties are broken by first appearance."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, key in enumerate(dict.fromkeys(ranking), start=1):
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda item: -item[1])


def bm25_rank(query: str, texts: list[str], limit: int) -> list[int]:
    """Return indices of texts with a positive BM25 score, best first."""
    import bm25s

    if not texts:
        return []
    corpus = bm25s.tokenize(texts, stopwords="en", return_ids=False, show_progress=False)
    terms = bm25s.tokenize([query], stopwords="en", return_ids=False, show_progress=False)[0]
    vocabulary = {token for tokens in corpus for token in tokens}
    terms = [t for t in terms if t in vocabulary]
    if not terms:
        return []
    model = bm25s.BM25()
    model.index(corpus, show_progress=False)
    scores = model.get_scores(terms)
    order = np.argsort(-scores, kind="stable")[:limit]
    return [int(i) for i in order if scores[i] > 0]


class Corpus:
    """All documents and vectors belonging to one session. Never serialised."""

    def __init__(self, settings: Settings, embedder: Embedder | None = None) -> None:
        self.settings = settings
        self.embedder = embedder
        self.documents: dict[str, Document] = {}
        self._vectors: dict[str, np.ndarray] = {}
        self.version = 0
        self.fallback_reason = ""

    @property
    def keyword_only(self) -> bool:
        return self.embedder is None

    @property
    def total_pages(self) -> int:
        return sum(d.page_count for d in self.documents.values())

    def count_tokens(self, text: str) -> int:
        return self.embedder.count_tokens(text) if self.embedder else approx_tokens(text)

    def add(self, data: bytes, filename: str) -> Document:
        """Parse, index and store one PDF, enforcing session limits."""
        digest = file_digest(data)
        for existing in self.documents.values():
            if existing.sha256 == digest:
                raise DocumentError(
                    f"{safe_filename(filename)} duplicates {existing.filename} and was skipped."
                )
        if len(self.documents) >= self.settings.max_files:
            raise DocumentError(f"A session holds at most {self.settings.max_files} PDFs.")
        remaining = self.settings.max_total_pages - self.total_pages
        if remaining <= 0:
            raise DocumentError("The combined page limit has been reached.")
        document = parse_pdf(data, filename, self.settings, self.count_tokens, remaining)
        self._embed(document)
        self.documents[document.doc_id] = document
        self.version += 1
        return document

    def _embed(self, document: Document) -> None:
        if not self.embedder:
            return
        # Keep inputs within the model limit even for dense tables or unusual text.
        size = min(self.settings.chunk_tokens, self.embedder.max_tokens - 8)
        if any(c.token_count > size for c in document.chunks):
            document.chunks = chunk_document(
                document, self.count_tokens, size, self.settings.chunk_overlap
            )
        try:
            vectors = self.embedder.encode_passages(
                [f"{c.context}\n{c.text}".strip() for c in document.chunks]
            )
        except Exception:
            self.embedder = None
            self._vectors.clear()
            self.fallback_reason = "Embedding failed; this session now uses keyword search."
            document.warnings.append(self.fallback_reason)
            return
        for chunk, vector in zip(document.chunks, vectors, strict=True):
            self._vectors[chunk.chunk_id] = vector

    def remove(self, doc_id: str) -> None:
        document = self.documents.pop(doc_id, None)
        if document:
            for chunk in document.chunks:
                self._vectors.pop(chunk.chunk_id, None)
            self.version += 1

    def clear(self) -> None:
        self.documents.clear()
        self._vectors.clear()
        self.version += 1

    def chunks(self, doc_ids: list[str], include_references: bool = False) -> list[Chunk]:
        return [
            chunk
            for doc_id in doc_ids
            if doc_id in self.documents
            for chunk in self.documents[doc_id].chunks
            if include_references or chunk.section not in SKIPPED_SECTIONS
        ]

    def search(self, query: str, doc_ids: list[str], k: int | None = None) -> list[Hit]:
        """Hybrid search over the selected documents only."""
        cfg = self.settings
        # Each requested fact is ranked on its own so one topic cannot crowd out another.
        parts = split_question(query)
        if len(parts) > 1 and k is None:
            k = max(cfg.top_k, 2 * len(parts) + 1)
        k = max(1, min(k or cfg.top_k, cfg.max_k))
        if len(parts) == 1 or k == 1:
            return self._rank(parts[0], doc_ids, k)
        rankings = [self._rank(part, doc_ids, k) for part in parts]
        # A part that names one paper ("the 3D U-Net ...") is also searched inside it.
        for part in parts:
            if named := named_documents(part, self.documents, doc_ids):
                rankings.append(self._rank(part, named, k))
        rankings.append(self._rank(query, doc_ids, k))
        merged: dict[str, Hit] = {}
        for position in range(k):
            for ranking in rankings:
                if position < len(ranking):
                    hit = ranking[position]
                    merged.setdefault(hit.chunk.chunk_id, hit)
                    if len(merged) == k:
                        return list(merged.values())
        return list(merged.values())

    def _rank(self, query: str, doc_ids: list[str], k: int) -> list[Hit]:
        """Rank one query against the selected documents."""
        cfg = self.settings
        pool = self.chunks(doc_ids)  # selection is applied before any ranking
        if not pool or not query.strip():
            return []
        by_id = {c.chunk_id: c for c in pool}
        keyword = [
            pool[i].chunk_id
            for i in bm25_rank(query, [f"{c.context}\n{c.text}" for c in pool], cfg.candidates)
        ]
        dense, similarity = [], {}
        query_vector = None
        if self.embedder:
            try:
                query_vector = self.embedder.encode_query(query)
            except Exception:
                self.fallback_reason = "The embedding model failed; using keyword search."
        if query_vector is not None:
            import faiss

            matrix = np.vstack([self._vectors[c.chunk_id] for c in pool])
            index = faiss.IndexFlatIP(matrix.shape[1])
            index.add(matrix)
            scores, positions = index.search(
                query_vector[None, :], min(cfg.candidates, len(pool))
            )
            for score, position in zip(scores[0], positions[0], strict=True):
                if position >= 0:
                    dense.append(pool[position].chunk_id)
                    similarity[pool[position].chunk_id] = float(score)
        hits, seen = [], set()
        for chunk_id, score in rrf([dense, keyword], cfg.rrf_k):
            chunk = by_id[chunk_id]
            fingerprint = (chunk.doc_id, re.sub(r"\W+", "", chunk.text.lower()))
            if fingerprint in seen:
                continue
            seen.add(fingerprint)
            hits.append(
                Hit(
                    chunk, score,
                    dense.index(chunk_id) + 1 if chunk_id in dense else None,
                    keyword.index(chunk_id) + 1 if chunk_id in keyword else None,
                    similarity.get(chunk_id),
                )
            )
            if len(hits) == k:
                break
        return hits

    def balanced_search(self, query: str, doc_ids: list[str], per_doc: int) -> list[Hit]:
        """Retrieve separately for each paper and interleave, so none is crowded out."""
        results = [self.search(query, [doc_id], per_doc) for doc_id in doc_ids]
        return [
            hits[i] for i in range(max(map(len, results), default=0))
            for hits in results if i < len(hits)
        ]

    def facet_search(
        self, facets: dict[str, tuple[str, tuple[str, ...]]], doc_ids: list[str]
    ) -> tuple[list[Hit], dict[str, list[str]]]:
        """Retrieve for each facet and paper; report facets with nothing found.

        ``facets`` maps a label to (query, preferred section names).
        """
        missing: dict[str, list[str]] = {}
        chosen: dict[str, Hit] = {}
        for label, (query, sections) in facets.items():
            for doc_id in doc_ids:
                hits = self.search(query, [doc_id], self.settings.max_k)
                in_section = [
                    Hit(c, 0.0, anchor=min(found[s] for s in sections if s in found))
                    for c in self.chunks([doc_id])
                    if set(sections) & set(found := chunk_sections(c))
                ]
                ranked = {h.chunk.chunk_id for h in hits}
                preferred = [h for h in in_section if h.chunk.chunk_id in ranked] or in_section
                if preferred:
                    hit = preferred[0]
                elif hits and (hits[0].keyword_rank or (hits[0].similarity or 0) >= 0.55):
                    hit = hits[0]
                else:
                    missing.setdefault(doc_id, []).append(label)
                    continue
                previous = chosen.get(hit.chunk.chunk_id)
                chosen[hit.chunk.chunk_id] = (
                    replace(previous, facets=(*previous.facets, label),
                            anchor=min(previous.anchor, hit.anchor))
                    if previous else replace(hit, facets=(label,))
                )
        return list(chosen.values()), missing
