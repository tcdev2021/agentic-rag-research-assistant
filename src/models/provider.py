"""A narrow language-model interface. Another provider only needs these two methods."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from src.config import Settings


class ProviderError(RuntimeError):
    """A model call failed. ``kind`` is quota, auth, timeout, format or unavailable."""

    def __init__(self, kind: str, message: str) -> None:
        super().__init__(message)
        self.kind = kind


@dataclass
class ModelReply:
    text: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    tokens: int = 0


class LLMProvider(Protocol):
    name: str
    model: str

    def complete_json(self, system: str, user: str, max_tokens: int, timeout: float
                      ) -> ModelReply: ...

    def select_tools(self, system: str, user: str, tools: list, timeout: float) -> ModelReply: ...


class GroqProvider:
    name = "Groq"

    def __init__(self, api_key: str, settings: Settings) -> None:
        self._key, self.model = api_key, settings.model

    def _client(self, max_tokens: int, timeout: float):
        from langchain_groq import ChatGroq

        kwargs: dict[str, Any] = {}
        if "gpt-oss" in self.model:
            kwargs["reasoning_effort"] = "low"
        # Retries are disabled so every provider call is counted by the agent.
        return ChatGroq(
            model=self.model, api_key=self._key, temperature=0.0, max_tokens=max_tokens,
            timeout=max(timeout, 1.0), max_retries=0, **kwargs,
        )

    def complete_json(self, system: str, user: str, max_tokens: int, timeout: float) -> ModelReply:
        client = self._client(max_tokens, timeout).bind(response_format={"type": "json_object"})
        return self._invoke(client, system, user)

    def select_tools(self, system: str, user: str, tools: list, timeout: float) -> ModelReply:
        client = self._client(600, timeout).bind_tools(tools, tool_choice="auto")
        return self._invoke(client, system, user)

    def _invoke(self, client, system: str, user: str) -> ModelReply:
        try:
            message = client.invoke([("system", system), ("human", user)])
        except Exception as exc:
            raise _classify(exc) from None  # the original may echo request content
        usage = getattr(message, "usage_metadata", None) or {}
        content = message.content if isinstance(message.content, str) else ""
        return ModelReply(
            text=content,  # reasoning fields are deliberately not read
            tool_calls=[{"name": c["name"], "args": c["args"]} for c in message.tool_calls],
            tokens=int(usage.get("total_tokens", 0)),
        )


def _classify(exc: Exception) -> ProviderError:
    status = getattr(exc, "status_code", None)
    name = type(exc).__name__
    if status == 429:
        return ProviderError("quota", "The model provider's rate or usage limit was reached.")
    if status in (401, 403):
        return ProviderError("auth", "The model provider rejected the API key.")
    if "Timeout" in name:
        return ProviderError("timeout", "The model request timed out.")
    if status in (400, 413):
        return ProviderError("format", "The model provider could not process the request.")
    return ProviderError("unavailable", f"The model provider is unavailable ({name}).")
