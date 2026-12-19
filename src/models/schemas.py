"""Validated data exchanged between the agent, the model and the interface."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

Kind = Literal["finding", "critique", "proposal", "interpretation"]
Status = Literal["supported", "partial", "insufficient", "interpretation"]
Level = Literal["full text", "abstract only", "metadata only"]


class Evidence(BaseModel):
    """One application-issued evidence item. The model may only refer to it by eid."""

    eid: str
    doc_id: str
    source: str
    page: int | None = None
    text: str
    level: Level = "full text"
    chunk_id: str = ""
    tables: list[list[list[str]]] = Field(default_factory=list)
    context: str = ""
    shortened: bool = False


class DraftClaim(BaseModel):
    """A claim as proposed by the model, before verification."""

    model_config = ConfigDict(extra="ignore")
    heading: str = ""
    text: str = Field(min_length=1, max_length=1500)
    kind: Kind = "finding"
    evidence_ids: list[str] = Field(default_factory=list, max_length=8)
    quote: str = Field("", max_length=1200)

    @field_validator("heading")
    @classmethod
    def short_heading(cls, value: str) -> str:
        if len(value) <= 100:
            return value
        return value[:100].rsplit(" ", 1)[0] + "…"


class DraftConflict(BaseModel):
    model_config = ConfigDict(extra="ignore")
    summary: str = Field(min_length=1, max_length=600)
    evidence_ids: list[str] = Field(default_factory=list, max_length=8)


class DraftAnswer(BaseModel):
    model_config = ConfigDict(extra="ignore")
    claims: list[DraftClaim] = Field(default_factory=list, max_length=30)
    not_found: list[str] = Field(default_factory=list, max_length=20)
    caveats: list[str] = Field(default_factory=list, max_length=20)
    conflicts: list[DraftConflict] = Field(default_factory=list, max_length=8)


class Citation(BaseModel):
    eid: str
    doc_id: str
    source: str
    page: int | None
    passage: str
    quote: str = ""
    level: Level = "full text"


class Claim(BaseModel):
    """A claim after code verification."""

    heading: str = ""
    text: str
    kind: Kind
    status: Status
    notes: list[str] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)


class Conflict(BaseModel):
    """Disagreement between passages, as reported by the model."""

    summary: str
    citations: list[Citation]
    # "non_comparable": the passages differ because the studies measured or split things
    # differently, which is not a contradiction.
    kind: Literal["conflict", "non_comparable"] = "conflict"


class Answer(BaseModel):
    """The validated result of one request."""

    outcome: Literal["answered", "partial", "abstained", "evidence_only", "external_proposal",
                     "clarify", "error"]
    claims: list[Claim] = Field(default_factory=list)
    suppressed: list[Claim] = Field(default_factory=list)
    conflicts: list[Conflict] = Field(default_factory=list)
    not_found: list[str] = Field(default_factory=list)
    caveats: list[str] = Field(default_factory=list)
    passages: list[Citation] = Field(default_factory=list)
    message: str = ""
    # Plain-language reason when an answer is incomplete or absent.
    diagnosis: str = ""
    proposal: dict[str, str] = Field(default_factory=dict)

    def doc_ids(self) -> set[str]:
        """Every document this answer was derived from."""
        cited = [c for claim in self.claims + self.suppressed for c in claim.citations]
        cited += [c for conflict in self.conflicts for c in conflict.citations]
        return {c.doc_id for c in cited + self.passages}


class VerdictItem(BaseModel):
    index: int
    verdict: Literal["supported", "partial", "unsupported"]


class Verdicts(BaseModel):
    verdicts: list[VerdictItem] = Field(default_factory=list, max_length=30)


# Tool argument schemas. extra="forbid" rejects invented parameters.


class ToolArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SearchArgs(ToolArgs):
    query: str = Field(min_length=2, max_length=500, description="What to look for")
    doc_ids: list[str] = Field(default_factory=list, description="Selected IDs; empty means all")


class PapersArgs(ToolArgs):
    doc_ids: list[str] = Field(default_factory=list, description="Selected IDs; empty means all")
    focus: str = Field("", max_length=300, description="Optional topic to focus on")


class CompareArgs(ToolArgs):
    doc_ids: list[str] = Field(default_factory=list, description="Two or more selected IDs")
    focus: str = Field("", max_length=300)


class AcademicSearchArgs(ToolArgs):
    query: str = Field(min_length=2, max_length=300, description="External literature query")


class DoiArgs(ToolArgs):
    doi: str = Field(min_length=7, max_length=200)
