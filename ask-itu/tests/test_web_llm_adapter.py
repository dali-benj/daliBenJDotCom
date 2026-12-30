"""The real LLM adapter against recorded-style OpenAI-compatible responses (REQ-SW-004, REQ-QA-005).

httpx.MockTransport stands in for the provider: no network.
"""

from __future__ import annotations

import json
import logging

import httpx
import pytest

from test_web_support import FIXTURES, SECRET_KEY, make_settings
from web_app import llm_adapter
from web_app.llm_adapter import (
    ChatMessage,
    LLMAuthError,
    LLMError,
    LLMMalformedResponseError,
    LLMRateLimitError,
    LLMRequestRejectedError,
    LLMUnavailableError,
    OpenAICompatibleChat,
    ToolCall,
    ToolSpec,
    Usage,
    build_chat_model,
    parse_chat_completion,
    tool_spec_from_mcp,
)

pytestmark = pytest.mark.anyio

TOOLS = [
    tool_spec_from_mcp(
        "resolve_rr_footnote",
        " Return the verbatim text of Article 5 footnotes. ",
        {"properties": {"footnote_ids": {"type": "array", "items": {"type": "string"}}}, "required": ["footnote_ids"]},
    )
]


def fixture(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def adapter(handler, **kwargs) -> OpenAICompatibleChat:
    return OpenAICompatibleChat(
        base_url="https://llm.example/v1/", model="fake-model-1", api_key=SECRET_KEY,
        transport=httpx.MockTransport(handler), **kwargs,
    )


@pytest.fixture(autouse=True)
def no_retry_delay(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(llm_adapter, "_RETRY_DELAY_S", 0.0)


async def test_tool_call_round_request_and_response():
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=fixture("chat_completion_tool_calls.json"))

    model = adapter(handler)
    result = await model.complete(
        [ChatMessage("system", "rules"), ChatMessage("user", "What applies at 3 500 MHz?")], tools=TOOLS, max_tokens=700
    )
    await model.aclose()

    request = seen[0]
    assert str(request.url) == "https://llm.example/v1/chat/completions"
    assert request.headers["authorization"] == f"Bearer {SECRET_KEY}"
    body = json.loads(request.content)
    assert body["model"] == "fake-model-1" and body["max_tokens"] == 700 and body["stream"] is False
    assert body["tool_choice"] == "auto"
    assert body["tools"] == [
        {
            "type": "function",
            "function": {
                "name": "resolve_rr_footnote",
                "description": "Return the verbatim text of Article 5 footnotes.",
                "parameters": {
                    "type": "object",
                    "properties": {"footnote_ids": {"type": "array", "items": {"type": "string"}}},
                    "required": ["footnote_ids"],
                },
            },
        }
    ]
    assert SECRET_KEY not in request.content.decode()

    assert result.content == "" and result.finish_reason == "tool_calls"
    assert result.tool_calls == (  # two parallel calls in one assistant message
        ToolCall("call_a1", "lookup_rr_article_allocation", {"freq_start_mhz": 3400, "freq_end_mhz": 3600, "region": "1"}),
        ToolCall("call_a2", "resolve_rr_footnote", {"footnote_ids": ["5.430A", "5.431"]}),
    )
    assert result.usage == Usage(input_tokens=1830, output_tokens=58)


async def test_tool_results_go_back_as_tool_role_messages_and_the_answer_is_read():
    bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json=fixture("chat_completion_answer.json"))

    calls = (ToolCall("call_a2", "resolve_rr_footnote", {"footnote_ids": ["5.430A"]}),)
    messages = [
        ChatMessage("system", "rules"),
        ChatMessage("user", "question"),
        ChatMessage("assistant", "", tool_calls=calls),
        ChatMessage("tool", "<tool_result>{}</tool_result>", tool_call_id="call_a2"),
    ]
    model = adapter(handler)
    result = await model.complete(messages, tools=TOOLS, allow_tool_calls=False, max_tokens=300)
    await model.aclose()

    sent = bodies[0]["messages"]
    assert [message["role"] for message in sent] == ["system", "user", "assistant", "tool"]
    assert sent[2]["tool_calls"][0] == {
        "id": "call_a2", "type": "function",
        "function": {"name": "resolve_rr_footnote", "arguments": '{"footnote_ids": ["5.430A"]}'},
    }
    assert sent[3] == {"role": "tool", "content": "<tool_result>{}</tool_result>", "tool_call_id": "call_a2"}
    assert bodies[0]["tool_choice"] == "none"
    assert result.tool_calls == () and result.content.endswith("[[RR 5.430A]].")
    assert result.usage == Usage(4210, 31)


async def test_auth_failure_is_typed_and_never_carries_the_key(caplog: pytest.LogCaptureFixture):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json=fixture("chat_error_401.json"))

    model = adapter(handler)
    with caplog.at_level(logging.DEBUG), pytest.raises(LLMAuthError) as raised:
        await model.complete([ChatMessage("user", "hi")], max_tokens=10)
    await model.aclose()

    error = raised.value
    assert error.code == "LLM_AUTH_FAILED" and "401" in str(error)
    for text in (str(error), repr(error), repr(error.__cause__), repr(error.__context__), repr(model), caplog.text):
        assert SECRET_KEY not in text and "sk-test" not in text


@pytest.mark.parametrize(
    ("status", "expected"),
    [(403, LLMAuthError), (429, LLMRateLimitError), (402, LLMRateLimitError), (400, LLMRequestRejectedError), (404, LLMRequestRejectedError)],
)
async def test_client_errors_are_typed_and_not_retried(status: int, expected: type[LLMError]):
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(status, json={"error": {"message": f"echo {SECRET_KEY}"}})

    model = adapter(handler)
    with pytest.raises(expected) as raised:
        await model.complete([ChatMessage("user", "hi")], max_tokens=10)
    await model.aclose()
    assert attempts == 1 and SECRET_KEY not in str(raised.value)


async def test_one_retry_on_5xx_then_success():
    statuses = iter([503, 200])

    def handler(request: httpx.Request) -> httpx.Response:
        status = next(statuses)
        return httpx.Response(status, json=fixture("chat_completion_answer.json") if status == 200 else {"error": "busy"})

    model = adapter(handler)
    result = await model.complete([ChatMessage("user", "hi")], max_tokens=10)
    await model.aclose()
    assert result.usage.output_tokens == 31


async def test_provider_unreachable_after_one_retry():
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        raise httpx.ConnectError("connection refused", request=request)

    model = adapter(handler)
    with pytest.raises(LLMUnavailableError) as raised:
        await model.complete([ChatMessage("user", "hi")], max_tokens=10)
    await model.aclose()
    assert attempts == 2 and raised.value.code == "LLM_UNREACHABLE" and SECRET_KEY not in str(raised.value)


async def test_timeout_is_reported_as_unreachable():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    model = adapter(handler, timeout_s=0.5)
    with pytest.raises(LLMUnavailableError, match="timeout"):
        await model.complete([ChatMessage("user", "hi")], max_tokens=10)
    await model.aclose()


@pytest.mark.parametrize(
    "body",
    [
        "not json at all",
        {"choices": []},
        {"choices": [{"message": {"role": "assistant", "content": None}}]},
        {"choices": [{"message": {"content": "", "tool_calls": [{"id": "x", "function": {"arguments": "{}"}}]}}]},
        ["a", "list"],
    ],
)
async def test_malformed_responses_are_typed(body):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text=body) if isinstance(body, str) else httpx.Response(200, json=body)

    model = adapter(handler)
    with pytest.raises(LLMMalformedResponseError):
        await model.complete([ChatMessage("user", "hi")], max_tokens=10)
    await model.aclose()


def test_invalid_tool_arguments_are_flagged_not_fatal():
    body = fixture("chat_completion_tool_calls.json")
    body["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] = '{"freq_start_mhz": 34'
    body["choices"][0]["message"]["tool_calls"][1]["function"]["arguments"] = "[1, 2]"
    result = parse_chat_completion(body)
    assert [(call.arguments, call.arguments_valid) for call in result.tool_calls] == [({}, False), ({}, False)]


def test_missing_usage_is_estimated_so_the_budget_still_counts():
    body = fixture("chat_completion_answer.json")
    del body["usage"]
    result = parse_chat_completion(body, request_chars=4000)
    assert result.usage.input_tokens == 1000 and result.usage.output_tokens > 0


async def test_tool_calls_are_dropped_when_only_text_was_allowed():
    def handler(request: httpx.Request) -> httpx.Response:
        body = fixture("chat_completion_tool_calls.json")
        body["choices"][0]["message"]["content"] = "Final text."
        return httpx.Response(200, json=body)

    model = adapter(handler)
    result = await model.complete([ChatMessage("user", "hi")], tools=TOOLS, allow_tool_calls=False, max_tokens=10)
    await model.aclose()
    assert result.content == "Final text." and result.tool_calls == ()


def test_factory_reads_only_the_three_settings(tmp_path):
    assert build_chat_model(make_settings(tmp_path, llm_api_key="")) is None
    assert build_chat_model(make_settings(tmp_path, llm_base_url="")) is None
    model = build_chat_model(make_settings(tmp_path, llm_base_url="https://api.deepseek.com/v1", llm_model="deepseek-chat"))
    assert model is not None and model.model == "deepseek-chat"
    assert model._url == "https://api.deepseek.com/v1/chat/completions"
    assert SECRET_KEY not in repr(model) and SECRET_KEY not in str(vars(model).get("_client"))


def test_tool_spec_is_plain_json_schema():
    spec = TOOLS[0]
    assert isinstance(spec, ToolSpec) and spec.parameters["type"] == "object"
