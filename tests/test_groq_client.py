"""The real ChatGroq client against a local stand-in server.

This checks what the libraries send and how they parse replies. It does not show that
Groq's service accepts the requests or behaves this way.
"""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from src.agent.tools import build_tools
from src.config import Settings
from src.models.provider import GroqProvider, ProviderError


@pytest.fixture
def server(monkeypatch):
    state = {"status": 200, "message": {"role": "assistant", "content": "{}"}, "requests": []}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["content-length"])))
            state["requests"].append((self.path, self.headers["authorization"], body))
            payload = {
                "id": "x", "object": "chat.completion", "created": 0, "model": body["model"],
                "choices": [{"index": 0, "finish_reason": "stop", "message": state["message"]}],
                "usage": {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10},
            }
            if state["status"] != 200:
                payload = {"error": {"message": "nope gsk_secret", "type": "x"}}
            data = json.dumps(payload).encode()
            self.send_response(state["status"])
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    monkeypatch.setenv("GROQ_API_BASE", f"http://127.0.0.1:{httpd.server_port}")
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy",
                 "all_proxy"):
        monkeypatch.delenv(name, raising=False)
    yield state
    httpd.shutdown()


def test_json_request_shape(server):
    reply = GroqProvider("test-key", Settings()).complete_json("Return JSON.", "hi", 50, 5)
    assert reply.text == "{}" and reply.tokens == 10
    path, auth, body = server["requests"][0]
    assert path == "/openai/v1/chat/completions" and auth == "Bearer test-key"
    assert body["model"] == "openai/gpt-oss-20b"
    assert body["response_format"] == {"type": "json_object"}
    assert body["reasoning_effort"] == "low" and body["max_tokens"] == 50


def test_tool_schemas_are_sent_and_calls_parsed(server, corpus):
    server["message"] = {
        "role": "assistant", "content": None, "reasoning": "private",
        "tool_calls": [{"id": "c1", "type": "function", "function": {
            "name": "review_paper", "arguments": '{"focus": "bias"}'}}],
    }
    tools = build_tools(corpus, list(corpus.documents))
    reply = GroqProvider("k", Settings()).select_tools("s", "u", tools, 5)
    assert reply.tool_calls == [{"name": "review_paper", "args": {"focus": "bias"}}]
    assert "private" not in reply.text
    sent = {t["function"]["name"]: t["function"] for t in server["requests"][0][2]["tools"]}
    assert len(sent) == 11 and server["requests"][0][2]["tool_choice"] == "auto"
    assert sent["search_documents"]["parameters"]["required"] == ["query"]


@pytest.mark.parametrize("status,kind", [(429, "quota"), (401, "auth"), (400, "format"),
                                         (500, "unavailable")])
def test_errors_are_classified_without_retries_or_leaks(server, status, kind):
    server["status"] = status
    with pytest.raises(ProviderError) as caught:
        GroqProvider("k", Settings()).complete_json("JSON", "hi", 50, 5)
    assert caught.value.kind == kind and "gsk_" not in str(caught.value)
    assert len(server["requests"]) == 1
