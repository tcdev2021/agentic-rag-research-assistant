"""Normalised bibliographic records from discovery services."""

from __future__ import annotations

import re
from html import unescape

from pydantic import BaseModel, Field

from src.models.schemas import Evidence, Level
from src.security import clean_text, safe_url

_DOI = re.compile(r"^10\.\d{4,9}/[^\s]+$")
ABSTRACT_LIMIT = 900


def normalize_doi(value: str | None) -> str | None:
    """Return a lower-case bare DOI, or None if the value is not one."""
    if not value:
        return None
    text = value.strip().lower()
    text = re.sub(r"^(https?://(dx\.)?doi\.org/|doi:\s*)", "", text).rstrip(".,;")
    return text if _DOI.match(text) and len(text) <= 200 else None


def plain_text(value: str | None, limit: int = ABSTRACT_LIMIT) -> str:
    """Strip markup from service text and cap its length."""
    text = re.sub(r"<[^>]*>", " ", unescape(value or ""))
    text = " ".join(clean_text(text).split())
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0] + " …"


class Record(BaseModel):
    """Missing fields stay None; nothing is filled in by guesswork."""

    title: str
    authors: list[str] = Field(default_factory=list)
    venue: str | None = None
    year: int | None = None
    doi: str | None = None
    citations: int | None = None
    access: str | None = None
    url: str | None = None
    abstract: str = ""
    source: str

    @property
    def level(self) -> Level:
        return "abstract only" if self.abstract else "metadata only"

    @property
    def key(self) -> str:
        return self.doi or f"{re.sub(r'[^a-z0-9]', '', self.title.lower())}:{self.year}"

    @property
    def link(self) -> str | None:
        return safe_url(f"https://doi.org/{self.doi}") if self.doi else safe_url(self.url)

    def as_evidence(self) -> Evidence:
        """Represent the record for synthesis while keeping its evidence level."""
        parts = [f"Title: {self.title}."]
        if self.authors:
            parts.append(f"Authors: {', '.join(self.authors[:8])}.")
        if self.venue:
            parts.append(f"Venue: {self.venue}.")
        if self.year:
            parts.append(f"Year: {self.year}.")
        if self.abstract:
            parts.append(f"Abstract: {self.abstract}")
        return Evidence(eid="E0", doc_id=f"x:{self.key}", source=self.title,
                        text=" ".join(parts), level=self.level)


def deduplicate(records: list[Record]) -> list[Record]:
    seen, unique = set(), []
    for record in records:
        if record.key not in seen:
            seen.add(record.key)
            unique.append(record)
    return unique
