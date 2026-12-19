"""Data types for parsed documents."""

from __future__ import annotations

from dataclasses import dataclass, field


class DocumentError(ValueError):
    """A file was rejected. The message is safe to show to the user."""


@dataclass(frozen=True)
class Chunk:
    """A passage with exact provenance: page_text[start:end] == text."""

    chunk_id: str
    doc_id: str
    filename: str
    page: int
    start: int
    end: int
    text: str
    section: str
    token_count: int
    context: str = ""  # table header carried over when a chunk starts inside a table


@dataclass(frozen=True)
class CaptionedTable:
    """A table rebuilt from word positions next to a "Table N" caption."""

    page: int
    caption: str
    rows: list[list[str]]  # header first; every row has the same number of cells


@dataclass
class Document:
    """One parsed PDF held in session memory."""

    doc_id: str
    filename: str
    sha256: str
    pages: list[str]
    title: str | None = None
    authors: list[str] = field(default_factory=list)
    year: int | None = None
    provenance: dict[str, str] = field(default_factory=dict)
    tables: dict[int, list[list[list[str]]]] = field(default_factory=dict)
    chunks: list[Chunk] = field(default_factory=list)
    captioned_tables: list[CaptionedTable] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def page_count(self) -> int:
        return len(self.pages)

    @property
    def label(self) -> str:
        return self.title or self.filename
