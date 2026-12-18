"""Shared fixtures. Fakes live only in tests; the application never simulates a model."""

from __future__ import annotations

import io
import json
import re
from pathlib import Path

import numpy as np
import pytest
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

from src.config import Settings
from src.models.provider import ModelReply
from src.retrieval.index import Corpus

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"
BODY = ("This invented report describes a small teaching study of image classification. "
        "The cohort has 120 patients and the model reached an accuracy of 0.81 on held-out data. "
        "No external validation was performed, which limits the conclusions that can be drawn. "
        "Images were split by patient so that nobody appears in two sets.")


def make_pdf(pages: list[str], encrypt: str | None = None) -> bytes:
    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=A4, encrypt=encrypt, invariant=1)
    for text in pages:
        y = 800
        for line in re.findall(r".{1,90}(?:\s|$)", text):
            pdf.drawString(40, y, line.strip())
            y -= 14
        pdf.showPage()
    pdf.save()
    return buffer.getvalue()


class FakeEmbedder:
    """Deterministic bag-of-words vectors, to exercise the dense path offline."""

    name, max_tokens = "fake", 512

    def count_tokens(self, text: str) -> int:
        return len(text.split()) + 2

    def encode_passages(self, texts: list[str]) -> np.ndarray:
        matrix = np.zeros((len(texts), 256), dtype="float32")
        for row, text in enumerate(texts):
            for word in re.findall(r"[a-z]+", text.lower()):
                matrix[row, sum(map(ord, word)) % 256] += 1
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        return matrix / np.where(norms == 0, 1, norms)

    def encode_query(self, text: str) -> np.ndarray:
        return self.encode_passages([text])[0]


class FakeProvider:
    """Scripted replies. Items are strings, dicts, tool-call lists or exceptions."""

    name, model = "fake", "fake-model"

    def __init__(self, replies=(), tool_calls=()):
        self.replies, self.tool_calls = list(replies), list(tool_calls)
        self.prompts: list[tuple[str, str]] = []

    def complete_json(self, system, user, max_tokens, timeout):
        self.prompts.append((system, user))
        reply = self.replies.pop(0) if self.replies else {"claims": []}
        if isinstance(reply, Exception):
            raise reply
        if callable(reply):
            reply = reply(json.loads(user.split("\nYour previous")[0]))
        return ModelReply(text=reply if isinstance(reply, str) else json.dumps(reply), tokens=100)

    def select_tools(self, system, user, tools, timeout):
        self.prompts.append((system, user))
        return ModelReply(tool_calls=self.tool_calls, tokens=50)


@pytest.fixture
def settings() -> Settings:
    return Settings()


@pytest.fixture(scope="session")
def sample_files() -> list[tuple[str, bytes]]:
    return [(p.name, p.read_bytes()) for p in sorted(EXAMPLES.glob("*.pdf"))]


@pytest.fixture
def corpus(settings, sample_files) -> Corpus:
    """Samples in order: A image-split, ... sorted by filename."""
    store = Corpus(settings)
    for name, data in sample_files:
        store.add(data, name)
    return store


def doc_id(store: Corpus, fragment: str) -> str:
    return next(d for d, doc in store.documents.items() if fragment in doc.filename)
