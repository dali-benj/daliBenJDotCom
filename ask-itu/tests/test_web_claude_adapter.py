"""Claude provider of the LLM adapter: request shape, response parsing and error mapping (no network)."""

from __future__ import annotations

import json
from typing import Any

import anthropic
import httpx2
import pytest

from one_itu_common.config import load_settings
from web_app.claude_adapter import BETAS, ClaudeChat, wire_messages
from web_app.llm_adapter import (
    ChatMessage,
    LLMAuthError,
    LLMMalformedResponseError,
    LLMRateLimitError,
    LLMRefusedError,
    LLMRequestRejectedError,
    LLMUnavailableError,
    ToolCall,
    ToolSpec,
    build_chat_model,
)

pytestmark = pytest.mark.anyio

SECRET = "sk-ant-test-0000-not-a-real-key"
TOOLS = [ToolSpec("resolve_rr_footnote", "Resolve footnotes.", {"type": "object", "properties": {"ids": {"type": "array"}}})]
USAGE = {"input_tokens": 100, "output_tokens": 20, "cache_creation_input_tokens": 30, "cache_read_input_tokens": 50}


def message_body(content: list[dict[str, Any]], stop_reason: str, **extra: Any) -> dict[str, Any]:
    return {
        "id": "msg_01", "type": "message", "role": "assistant", "model": "claude-opus-5-6",
        "content": content, "stop_reason": stop_reason, "stop_sequence": None, "usage": USAGE, **extra,
    }


def make_model(handler) -> tuple[ClaudeChat, list[httpx2.Request]]:
    seen: list[httpx2.Request] = []

    def record(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        return handler(request)

    client = anthropic.DefaultAsyncHttpxClient(transport=httpx2.MockTransport(record))
    return ClaudeChat(model="claude-opus-5-6", api_key=SECRET, effort="medium", http_client=client), seen


TOOL_TURN = [
    {"type": "thinking", "thinking": "", "signature": "sig-1"},
    {"type": "tool_use", "id": "toolu_1", "name": "resolve_rr_footnote", "input": {"ids": ["5.430A"]}},
]


async def test_tool_round_then_answer_replays_the_raw_assistant_turn():
    replies = [
        message_body(TOOL_TURN, "tool_use"),
        message_body([{"type": "text", "text": "Footnote 5.430A applies [[RR 5.430A]]."}], "end_turn"),
    ]
    model, seen = make_model(lambda request: httpx2.Response(200, json=replies[len(seen) - 1]))
    messages = [ChatMessage("system", "You are a gateway."), ChatMessage("user", "Explain 5.430A")]

    first = await model.complete(messages, tools=TOOLS, max_tokens=1500)
    assert first.tool_calls == (ToolCall("toolu_1", "resolve_rr_footnote", {"ids": ["5.430A"]}),)
    assert first.finish_reason == "tool_calls"
    assert (first.usage.input_tokens, first.usage.output_tokens) == (180, 20)  # cached input counted in full

    messages.append(ChatMessage("assistant", first.content, tool_calls=first.tool_calls, provider_state=first.provider_state))
    messages.append(ChatMessage("tool", "<tool_result>text of 5.430A</tool_result>", tool_call_id="toolu_1"))
    second = await model.complete(messages, tools=TOOLS, allow_tool_calls=False, max_tokens=1500)
    assert second.content.startswith("Footnote 5.430A") and second.tool_calls == ()
    await model.aclose()

    one, two = (json.loads(request.content) for request in seen)
    assert one["model"] == "claude-opus-5-6" and one["system"] == "You are a gateway."
    assert one["max_tokens"] == 16_000  # thinking shares the cap, so the caller's 1500 is raised
    assert one["output_config"] == {"effort": "medium"} and one["fallbacks"] == "default"
    assert one["thinking"] == {"type": "adaptive", "block_binding": {"prefix_mismatch_behavior": "drop_block"}}
    assert "temperature" not in one and one["tool_choice"] == {"type": "auto"}
    assert one["tools"] == [{"name": "resolve_rr_footnote", "description": "Resolve footnotes.", "input_schema": TOOLS[0].parameters}]
    assert seen[0].headers["anthropic-beta"].split(",") == BETAS
    # Second request: same system and tools, the first turn replayed verbatim (thinking block included).
    assert two["system"] == one["system"] and two["tools"] == one["tools"]
    assert two["tool_choice"] == {"type": "none"}
    assert two["messages"][0] == {"role": "user", "content": "Explain 5.430A"}
    assert [block["type"] for block in two["messages"][1]["content"]] == ["thinking", "tool_use"]
    assert two["messages"][1]["content"][0]["signature"] == "sig-1"
    assert two["messages"][2] == {
        "role": "user",
        "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "<tool_result>text of 5.430A</tool_result>"}],
    }


def test_parallel_tool_results_share_one_user_message_and_plain_history_is_rebuilt():
    calls = (ToolCall("a", "t", {"x": 1}), ToolCall("b", "t", {"x": 2}))
    system, wire = wire_messages([
        ChatMessage("system", "S1"), ChatMessage("system", "S2"), ChatMessage("user", "Q"),
        ChatMessage("assistant", "", tool_calls=calls),
        ChatMessage("tool", "r1", tool_call_id="a"), ChatMessage("tool", "", tool_call_id="b"),
        ChatMessage("assistant", "draft"), ChatMessage("user", "repair this"),
    ])
    assert system == "S1\n\nS2"
    assert [entry["role"] for entry in wire] == ["user", "assistant", "user", "assistant", "user"]
    assert [block["type"] for block in wire[1]["content"]] == ["tool_use", "tool_use"]
    assert [block["tool_use_id"] for block in wire[2]["content"]] == ["a", "b"]
    assert wire[2]["content"][1]["content"] == "(empty result)"
    assert wire[3]["content"] == [{"type": "text", "text": "draft"}]


async def test_tool_calls_are_ignored_unless_the_stop_reason_is_tool_use():
    truncated = message_body([{"type": "text", "text": "Partial"}, TOOL_TURN[1]], "max_tokens")
    model, _ = make_model(lambda request: httpx2.Response(200, json=truncated))
    result = await model.complete([ChatMessage("user", "Q")], tools=TOOLS, max_tokens=1500)
    assert result.tool_calls == () and result.content == "Partial" and result.finish_reason == "length"

    empty = message_body([TOOL_TURN[0]], "max_tokens")
    model, _ = make_model(lambda request: httpx2.Response(200, json=empty))
    with pytest.raises(LLMMalformedResponseError):
        await model.complete([ChatMessage("user", "Q")], tools=TOOLS, max_tokens=1500)


async def test_refusal_is_a_typed_error():
    refusal = message_body([], "refusal", stop_details={"type": "refusal", "category": "cyber", "explanation": "x"})
    model, _ = make_model(lambda request: httpx2.Response(200, json=refusal))
    with pytest.raises(LLMRefusedError) as caught:
        await model.complete([ChatMessage("user", "Q")], max_tokens=1500)
    assert caught.value.code == "LLM_REFUSED"


@pytest.mark.parametrize(
    ("status", "error_type", "expected"),
    [
        (401, "authentication_error", LLMAuthError),
        (403, "permission_error", LLMAuthError),
        (429, "rate_limit_error", LLMRateLimitError),
        (400, "invalid_request_error", LLMRequestRejectedError),
        (404, "not_found_error", LLMRequestRejectedError),
        (529, "overloaded_error", LLMUnavailableError),
    ],
)
async def test_http_errors_map_to_typed_errors_without_the_key_or_the_provider_text(status, error_type, expected, monkeypatch):
    monkeypatch.setattr("anthropic._base_client.BaseClient._calculate_retry_timeout", lambda *args, **kwargs: 0.0)
    body = {"type": "error", "error": {"type": error_type, "message": f"provider text that echoes {SECRET}"}}
    model, _ = make_model(lambda request: httpx2.Response(status, json=body))
    with pytest.raises(expected) as caught:
        await model.complete([ChatMessage("user", "Q")], max_tokens=1500)
    assert SECRET not in str(caught.value) and "provider text" not in str(caught.value)
    assert SECRET not in repr(model)


async def test_connection_failure_is_unavailable(monkeypatch):
    monkeypatch.setattr("anthropic._base_client.BaseClient._calculate_retry_timeout", lambda *args, **kwargs: 0.0)

    def fail(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("no route", request=request)

    model, seen = make_model(fail)
    with pytest.raises(LLMUnavailableError):
        await model.complete([ChatMessage("user", "Q")], max_tokens=1500)
    assert len(seen) == 2  # one request plus one retry


def test_settings_pick_the_claude_provider_and_its_list_prices(monkeypatch):
    for name in ("LLM_PROVIDER", "LLM_BASE_URL", "LLM_MODEL", "LLM_API_KEY",
                 "LLM_USD_PER_MTOK_INPUT", "LLM_USD_PER_MTOK_OUTPUT", "LLM_EFFORT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("CLAUDE_API_KEY", raising=False)
    assert load_settings().llm_configured is False and build_chat_model(load_settings()) is None

    monkeypatch.setenv("CLAUDE_API_KEY", SECRET)
    settings = load_settings()
    assert (settings.llm_provider, settings.llm_model, settings.llm_configured) == ("anthropic", "claude-sonnet-5-6", True)
    assert (settings.llm_usd_per_mtok_input, settings.llm_usd_per_mtok_output) == (2.0, 10.0)
    model = build_chat_model(settings)
    assert isinstance(model, ClaudeChat) and model.effort == "medium"

    monkeypatch.setenv("LLM_BASE_URL", "https://api.example.com/v1")
    monkeypatch.setenv("LLM_MODEL", "some-model")
    settings = load_settings()
    assert settings.llm_provider == "openai" and settings.llm_usd_per_mtok_input == 0.0
    assert type(build_chat_model(settings)).__name__ == "OpenAICompatibleChat"


async def test_haiku_requests_carry_no_fallbacks_parameter():
    seen: list[httpx2.Request] = []

    def reply(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        return httpx2.Response(200, json=message_body([{"type": "text", "text": "ok"}], "end_turn"))

    client = anthropic.DefaultAsyncHttpxClient(transport=httpx2.MockTransport(reply))
    model = ClaudeChat(model="claude-haiku-5-5", api_key=SECRET, http_client=client)
    await model.complete([ChatMessage("user", "Q")], max_tokens=1500)
    body = json.loads(seen[0].content)
    assert "fallbacks" not in body and seen[0].headers["anthropic-beta"] == BETAS[1]
