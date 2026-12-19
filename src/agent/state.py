"""Typed state carried through the agent graph."""

from __future__ import annotations

from typing import TypedDict

from src.agent.tools import ToolCall
from src.models.schemas import Answer, Claim, DraftAnswer, Evidence
from src.retrieval.index import Hit


class AgentState(TypedDict, total=False):
    question: str
    selected_ids: list[str]
    history: list[dict]
    task: str | None
    query: str
    tool_calls: list[ToolCall]
    tools_run: list[str]
    hits: list[Hit]
    records: list[Evidence]
    evidence: list[Evidence]
    missing: dict[str, list[str]]
    proposal: dict[str, str]
    coverage: float
    retries: int
    model_calls: int
    tokens: int
    started: float
    errors: list[str]
    events: list[dict]
    draft: DraftAnswer | None
    claims: list[Claim]
    pending: list[int]
    answer: Answer | None
    filled: bool
    notes: list[str]
