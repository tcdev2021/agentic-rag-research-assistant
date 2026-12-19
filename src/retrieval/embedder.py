"""Local sentence-embedding model. The model is read-only and safe to share."""

from __future__ import annotations

import logging
import threading
from typing import Protocol

import numpy as np

log = logging.getLogger(__name__)
MODEL_REVISIONS = {
    "BAAI/bge-small-en-v1.5": "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
    "sentence-transformers/all-MiniLM-L6-v2": "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
}
QUERY_PREFIXES = {
    "BAAI/bge-small-en-v1.5": "Represent this sentence for searching relevant passages: ",
}


class Embedder(Protocol):
    name: str
    max_tokens: int

    def count_tokens(self, text: str) -> int: ...
    def encode_passages(self, texts: list[str]) -> np.ndarray: ...
    def encode_query(self, text: str) -> np.ndarray: ...


class SentenceEmbedder:
    """Wrap a SentenceTransformer with query formatting and L2 normalisation."""

    def __init__(self, name: str, revision: str = "") -> None:
        from sentence_transformers import SentenceTransformer

        self.name = name
        self._model = SentenceTransformer(
            name, revision=revision or MODEL_REVISIONS.get(name), device="cpu"
        )
        self._tokenizer = self._model.tokenizer
        self.max_tokens = int(self._model.max_seq_length or 512)
        self.query_prefix = QUERY_PREFIXES.get(name, "")
        self._lock = threading.Lock()

    def count_tokens(self, text: str) -> int:
        """Token count including the model's special tokens."""
        with self._lock:  # the fast tokenizer is not safe for concurrent use
            return len(self._tokenizer.encode(text, add_special_tokens=True, verbose=False))

    def _encode(self, texts: list[str]) -> np.ndarray:
        with self._lock:
            vectors = self._model.encode(
                texts, normalize_embeddings=True, show_progress_bar=False, batch_size=32
            )
        return np.asarray(vectors, dtype="float32")

    def encode_passages(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts)

    def encode_query(self, text: str) -> np.ndarray:
        return self._encode([self.query_prefix + text])[0]


def load_embedder(name: str, revision: str = "") -> tuple[Embedder | None, str]:
    """Return (embedder, "") or (None, reason) so the app can fall back to keyword search."""
    try:
        return SentenceEmbedder(name, revision), ""
    except Exception as exc:
        log.warning("Embedding model failed to load: %s", type(exc).__name__)
        return None, f"The embedding model could not be loaded ({type(exc).__name__})."
