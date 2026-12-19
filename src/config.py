"""Runtime settings, read from environment variables or Streamlit secrets."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, fields
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# External tracing is off by default; document text must never reach a tracing service.
os.environ["LANGSMITH_TRACING"] = "false"
os.environ["LANGCHAIN_TRACING_V2"] = "false"
# Client libraries log URLs (with search terms) and payloads at verbose levels; keep them quiet.
os.environ.pop("GROQ_LOG", None)
for _name in ("httpx", "httpcore", "groq"):
    logging.getLogger(_name).setLevel(logging.WARNING)


def get_secret(name: str) -> str | None:
    """Return a secret from the environment or Streamlit secrets, or None if unset."""
    value = os.environ.get(name)
    if value:
        return value.strip() or None
    try:
        import streamlit as st

        value = st.secrets.get(name)
    except Exception:  # no secrets file, or running outside Streamlit
        return None
    return str(value).strip() or None if value else None


@dataclass(frozen=True)
class Settings:
    """Limits and model choices. Each field can be overridden by CITELUMA_<NAME>."""

    # Ingestion
    max_files: int = 5
    max_file_mb: int = 10
    max_total_pages: int = 150
    max_question_chars: int = 2000
    parser_timeout_s: int = 45
    parser_memory_mb: int = 1536
    # Chunking and retrieval
    chunk_tokens: int = 350
    chunk_overlap: int = 60
    candidates: int = 10
    rrf_k: int = 60
    top_k: int = 5
    max_k: int = 8
    keyword_only: bool = False
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_revision: str = ""
    # Language model
    model: str = "openai/gpt-oss-20b"
    max_output_tokens: int = 1800
    context_token_budget: int = 3200
    request_token_budget: int = 16000
    max_model_calls: int = 4
    max_tool_calls: int = 4
    max_retrieval_retries: int = 1
    recursion_limit: int = 15
    max_elapsed_s: float = 90.0
    history_turns: int = 4
    # Quotas
    session_model_requests: int = 30
    session_discovery_requests: int = 40
    app_model_calls_per_minute: int = 10
    app_model_calls_per_day: int = 100
    app_discovery_calls_per_minute: int = 30
    # Project links
    repository_url: str = ""

    @classmethod
    def load(cls) -> Settings:
        """Build settings, applying any CITELUMA_* overrides."""
        overrides: dict[str, object] = {}
        for item in fields(cls):
            raw = get_secret(f"CITELUMA_{item.name.upper()}")
            if raw is None:
                continue
            if isinstance(item.default, bool):
                overrides[item.name] = raw.lower() in {"1", "true", "yes", "on"}
            elif isinstance(item.default, (int, float)):
                overrides[item.name] = type(item.default)(raw)
            else:
                overrides[item.name] = raw
        return cls(**overrides)
