"""Provider-agnostic LLM adapter with tool calling (REQ-SW-004, REQ-QA-005, SAD ADR-008).

The orchestrator depends only on the `ChatModel` protocol and the small neutral types below.
`OpenAICompatibleChat` implements it for any OpenAI-compatible Chat Completions endpoint, chosen by
three environment variables (LLM_BASE_URL, LLM_MODEL, LLM_API_KEY), for example
`https://api.deepseek.com/v1` with `deepseek-chat`. It is built on httpx: no vendor SDK.

Each round is one non-streamed request. The citation validator must read the complete answer
before the first `answer_token` leaves the server (REQ-FN-403), so provider-side streaming would
not reach the browser any sooner, and a non-streamed response always carries the `usage` block the
daily budget needs (REQ-QA-004), which streamed responses of some compatible providers omit.

The API key is sent in the Authorization header and nowhere else: it is not part of any exception
message, log record or repr, and provider error bodies (which can echo a key) are never forwarded.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol

import anyio
import httpx

from one_itu_common.config import Settings

logger = logging.getLogger("one_itu.web.llm")

Role = Literal["system", "user", "assistant", "tool"]


# --------------------------------------------------------------------------------------
# Neutral types
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ToolSpec:
    """A callable tool as the model sees it: name, description and a JSON Schema for the arguments."""

    name: str
    description: str
    parameters: dict[str, Any]


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]
    arguments_valid: bool = True  # False when the model sent arguments that are not a JSON object


@dataclass(frozen=True)
class ChatMessage:
    role: Role
    content: str
    tool_calls: tuple[ToolCall, ...] = ()  # assistant messages only
    tool_call_id: str | None = None        # tool messages only
    # Assistant messages only: what the provider needs back verbatim on the next request (for Claude,
    # the raw content blocks, thinking blocks included). Opaque to the orchestrator.
    provider_state: Any = None


@dataclass(frozen=True)
class Usage:
    input_tokens: int
    output_tokens: int


@dataclass(frozen=True)
class ChatResult:
    content: str
    tool_calls: tuple[ToolCall, ...]
    usage: Usage
    finish_reason: str | None = None
    provider_state: Any = None  # see ChatMessage.provider_state


class ChatModel(Protocol):
    """One method. A different provider style needs a new class with this method and nothing else."""

    model: str

    async def complete(
        self,
        messages: Sequence[ChatMessage],
        *,
        tools: Sequence[ToolSpec] = (),
        allow_tool_calls: bool = True,
        max_tokens: int,
    ) -> ChatResult: ...


def tool_spec_from_mcp(name: str, description: str, input_schema: dict[str, Any]) -> ToolSpec:
    """Convert one MCP tool definition into a function definition. The MCP inputSchema is already JSON Schema."""
    parameters = dict(input_schema)
    parameters.setdefault("type", "object")
    parameters.setdefault("properties", {})
    return ToolSpec(name=name, description=description.strip(), parameters=parameters)


# --------------------------------------------------------------------------------------
# Errors
# --------------------------------------------------------------------------------------


class LLMError(Exception):
    """Base class. `code` is safe to show to a visitor; the message never contains provider output."""

    code = "LLM_ERROR"


class LLMAuthError(LLMError):
    code = "LLM_AUTH_FAILED"


class LLMRateLimitError(LLMError):
    """HTTP 429, or 402 from providers that signal an exhausted balance that way."""

    code = "LLM_RATE_LIMITED"


class LLMUnavailableError(LLMError):
    """Timeout, connection failure or a 5xx answer, after one retry."""

    code = "LLM_UNREACHABLE"


class LLMRequestRejectedError(LLMError):
    """The provider refused the request itself (other 4xx), for example a context that is too long."""

    code = "LLM_REQUEST_REJECTED"


class LLMMalformedResponseError(LLMError):
    code = "LLM_MALFORMED_RESPONSE"


class LLMRefusedError(LLMError):
    """The model declined to answer (a safety refusal), also after the provider's own fallback."""

    code = "LLM_REFUSED"


# --------------------------------------------------------------------------------------
# OpenAI-compatible Chat Completions
# --------------------------------------------------------------------------------------

_RETRY_DELAY_S = 0.5


def _wire_message(message: ChatMessage) -> dict[str, Any]:
    wire: dict[str, Any] = {"role": message.role, "content": message.content}
    if message.role == "assistant" and message.tool_calls:
        wire["tool_calls"] = [
            {
                "id": call.id,
                "type": "function",
                "function": {"name": call.name, "arguments": json.dumps(call.arguments, ensure_ascii=False)},
            }
            for call in message.tool_calls
        ]
    if message.role == "tool":
        wire["tool_call_id"] = message.tool_call_id
    return wire


def _wire_tool(tool: ToolSpec) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {"name": tool.name, "description": tool.description, "parameters": tool.parameters},
    }


def _parse_tool_call(raw: Any, position: int) -> ToolCall:
    function = raw.get("function") if isinstance(raw, dict) else None
    if not isinstance(function, dict) or not isinstance(function.get("name"), str):
        raise LLMMalformedResponseError("The model returned a tool call without a function name.")
    call_id = raw.get("id") if isinstance(raw.get("id"), str) and raw.get("id") else f"call_{position}"
    arguments = function.get("arguments")
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments) if arguments.strip() else {}
        except json.JSONDecodeError:
            return ToolCall(id=call_id, name=function["name"], arguments={}, arguments_valid=False)
    if not isinstance(arguments, dict):
        return ToolCall(id=call_id, name=function["name"], arguments={}, arguments_valid=False)
    return ToolCall(id=call_id, name=function["name"], arguments=arguments)


def _estimated_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def _parse_usage(body: dict[str, Any], request_chars: int, content: str) -> Usage:
    usage = body.get("usage")
    if isinstance(usage, dict):
        prompt, completion = usage.get("prompt_tokens"), usage.get("completion_tokens")
        if isinstance(prompt, int) and isinstance(completion, int):
            return Usage(input_tokens=prompt, output_tokens=completion)
    # A provider that omits usage must still count against the daily budget: charge an estimate.
    return Usage(input_tokens=max(1, request_chars // 4), output_tokens=_estimated_tokens(content))


def parse_chat_completion(body: Any, request_chars: int = 0) -> ChatResult:
    """Turn a Chat Completions response body into a ChatResult, or raise LLMMalformedResponseError."""
    if not isinstance(body, dict):
        raise LLMMalformedResponseError("The model response is not a JSON object.")
    choices = body.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise LLMMalformedResponseError("The model response has no choices.")
    message = choices[0].get("message")
    if not isinstance(message, dict):
        raise LLMMalformedResponseError("The model response has no message.")
    content = message.get("content")
    content = content if isinstance(content, str) else ""
    raw_calls = message.get("tool_calls") or []
    if not isinstance(raw_calls, list):
        raise LLMMalformedResponseError("The model returned tool calls in an unknown format.")
    tool_calls = tuple(_parse_tool_call(raw, position) for position, raw in enumerate(raw_calls))
    if not content.strip() and not tool_calls:
        raise LLMMalformedResponseError("The model returned neither text nor tool calls.")
    finish_reason = choices[0].get("finish_reason")
    return ChatResult(
        content=content,
        tool_calls=tool_calls,
        usage=_parse_usage(body, request_chars, content),
        finish_reason=finish_reason if isinstance(finish_reason, str) else None,
    )


class OpenAICompatibleChat:
    """`ChatModel` over `POST {base_url}/chat/completions`."""

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str,
        timeout_s: float = 60.0,
        temperature: float = 0.1,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.model = model
        self.temperature = temperature
        self._url = f"{base_url.rstrip('/')}/chat/completions"
        self._api_key = api_key
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(timeout_s, connect=min(10.0, timeout_s)),
            transport=transport,
            follow_redirects=False,
        )

    def __repr__(self) -> str:  # never show the key
        return f"OpenAICompatibleChat(model={self.model!r})"

    async def aclose(self) -> None:
        await self._client.aclose()

    async def complete(
        self,
        messages: Sequence[ChatMessage],
        *,
        tools: Sequence[ToolSpec] = (),
        allow_tool_calls: bool = True,
        max_tokens: int,
    ) -> ChatResult:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [_wire_message(message) for message in messages],
            "max_tokens": max_tokens,
            "temperature": self.temperature,
            "stream": False,
        }
        if tools:
            payload["tools"] = [_wire_tool(tool) for tool in tools]
            payload["tool_choice"] = "auto" if allow_tool_calls else "none"
        content = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        response = await self._post_with_retry(content)
        try:
            body = response.json()
        except ValueError:
            raise LLMMalformedResponseError("The model response is not valid JSON.") from None
        result = parse_chat_completion(body, request_chars=len(content))
        if not allow_tool_calls and result.tool_calls:
            # A provider that ignores tool_choice "none": keep the text, drop the calls.
            if not result.content.strip():
                raise LLMMalformedResponseError("The model returned tool calls where only text was allowed.")
            result = ChatResult(result.content, (), result.usage, result.finish_reason)
        return result

    async def _post_with_retry(self, content: bytes) -> httpx.Response:
        """One request plus one retry on transport errors and 5xx answers (REQ-SW-004)."""
        headers = {"Authorization": f"Bearer {self._api_key}", "Content-Type": "application/json"}
        failure = "no answer"
        for attempt in (1, 2):
            try:
                response = await self._client.post(self._url, content=content, headers=headers)
            except httpx.TimeoutException:
                failure = "timeout"
            except httpx.TransportError as exc:
                failure = type(exc).__name__
            else:
                if response.status_code < 400:
                    return response
                if response.status_code < 500:
                    raise _client_error(response.status_code)
                failure = f"HTTP {response.status_code}"
            if attempt == 1:
                logger.warning("LLM request failed (%s); retrying once", failure)
                await anyio.sleep(_RETRY_DELAY_S)
        raise LLMUnavailableError(f"The LLM provider did not answer ({failure}).")


def _client_error(status: int) -> LLMError:
    """Map a 4xx status to a typed error. The response body is never read: it can echo credentials."""
    if status in (401, 403):
        return LLMAuthError(f"The LLM provider rejected the credentials (HTTP {status}).")
    if status in (402, 429):
        return LLMRateLimitError(f"The LLM provider reported a rate or quota limit (HTTP {status}).")
    return LLMRequestRejectedError(f"The LLM provider rejected the request (HTTP {status}).")


def build_chat_model(settings: Settings, *, transport: httpx.AsyncBaseTransport | None = None) -> ChatModel | None:
    """The configured model, or None when the key (or, for an OpenAI-compatible endpoint, URL or model) is missing."""
    if not settings.llm_configured:
        return None
    if settings.llm_provider == "anthropic":
        from .claude_adapter import ClaudeChat  # imported here: the SDK is only needed for this provider

        return ClaudeChat(
            model=settings.llm_model,
            api_key=settings.llm_api_key,
            effort=settings.llm_effort,
            timeout_s=settings.llm_timeout_s,
        )
    return OpenAICompatibleChat(
        base_url=settings.llm_base_url,
        model=settings.llm_model,
        api_key=settings.llm_api_key,
        timeout_s=settings.llm_timeout_s,
        transport=transport,
    )
