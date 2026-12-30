"""Claude provider for the `ChatModel` protocol, on the official Anthropic SDK (Messages API).

Selected with LLM_PROVIDER=anthropic (or by default when a key is set and LLM_BASE_URL is not).
The orchestrator keeps its neutral message list; this module translates it per request.

Rules of the current Claude models that shape the code:

* Thinking is always on and cannot be switched off. Depth is set with `output_config.effort`.
  `max_tokens` covers thinking and answer together, so it is never set below 16 000.
* Thinking blocks are bound to the conversation that produced them. The assistant turns of the
  tool loop are therefore sent back exactly as received (`ChatMessage.provider_state` holds the
  raw content blocks), and the history is append-only. `prefix_mismatch_behavior: "drop_block"`
  makes the API drop a block that no longer fits instead of failing the turn.
* Forced tool use and sampling parameters (temperature) are rejected: `tool_choice` is only
  `auto` or `none`, and no temperature is sent.
* A safety refusal arrives as HTTP 200 with `stop_reason: "refusal"`. Server-side fallbacks are on
  (`fallbacks: "default"`), so the API first retries on a fallback model in the same call.
* Tool calls run only when `stop_reason` is `tool_use`.

Each round is one non-streamed request, like the OpenAI-compatible adapter: the citation validator
must read the whole answer before the first token leaves the server (REQ-FN-403).

The API key is given to the SDK client and nowhere else. Provider error messages are not logged
or forwarded: only the status, the error type and the request id.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any

import anthropic

from .llm_adapter import (
    ChatMessage,
    ChatResult,
    LLMAuthError,
    LLMMalformedResponseError,
    LLMRateLimitError,
    LLMRefusedError,
    LLMRequestRejectedError,
    LLMUnavailableError,
    ToolCall,
    ToolSpec,
    Usage,
)

logger = logging.getLogger("one_itu.web.llm")

BETAS = ["server-side-fallback-2026-07-01", "thinking-binding-controls-2026-08-01"]
MIN_MAX_TOKENS = 16_000
EFFORT_LEVELS = ("low", "medium", "high", "xhigh", "max")
_FINISH_REASONS = {"end_turn": "stop", "tool_use": "tool_calls", "max_tokens": "length", "stop_sequence": "stop"}


def wire_tools(tools: Sequence[ToolSpec]) -> list[dict[str, Any]]:
    """Tool definitions in Messages API form. The order follows the caller, which keeps it stable."""
    return [{"name": tool.name, "description": tool.description, "input_schema": tool.parameters} for tool in tools]


def wire_messages(messages: Sequence[ChatMessage]) -> tuple[str, list[dict[str, Any]]]:
    """(top-level system prompt, `messages` array) for one request.

    Leading system messages become the system prompt. Consecutive tool messages become one user
    message that holds all their `tool_result` blocks, as the API expects for parallel tool calls.
    """
    system_parts: list[str] = []
    wire: list[dict[str, Any]] = []
    results: list[dict[str, Any]] | None = None  # the open tool_result message, if the last entry is one
    leading = True
    for message in messages:
        if message.role == "system" and leading:
            system_parts.append(message.content)
            continue
        leading = False
        if message.role == "tool":
            block = {
                "type": "tool_result",
                "tool_use_id": message.tool_call_id or "",
                "content": message.content or "(empty result)",
            }
            if results is None:
                results = [block]
                wire.append({"role": "user", "content": results})
            else:
                results.append(block)
            continue
        results = None
        if message.role == "assistant":
            content = message.provider_state if message.provider_state is not None else _assistant_blocks(message)
            if content:
                wire.append({"role": "assistant", "content": content})
        else:  # "user", or a system message that arrives mid-conversation
            wire.append({"role": message.role, "content": message.content})
    return "\n\n".join(part for part in system_parts if part), wire


def _assistant_blocks(message: ChatMessage) -> list[dict[str, Any]]:
    blocks: list[dict[str, Any]] = []
    if message.content.strip():
        blocks.append({"type": "text", "text": message.content})
    for call in message.tool_calls:
        blocks.append({"type": "tool_use", "id": call.id, "name": call.name, "input": call.arguments})
    return blocks


def parse_message(response: Any, *, allow_tool_calls: bool) -> ChatResult:
    """Turn a Messages API response into a ChatResult, or raise a typed LLMError."""
    stop_reason = getattr(response, "stop_reason", None)
    if stop_reason == "refusal":
        details = getattr(response, "stop_details", None)
        logger.warning("the model declined the request (category %s)", getattr(details, "category", None))
        raise LLMRefusedError("The model declined to answer this request.")
    blocks = list(getattr(response, "content", None) or [])
    text = "".join(block.text for block in blocks if getattr(block, "type", None) == "text")
    calls: tuple[ToolCall, ...] = ()
    if stop_reason == "tool_use" and allow_tool_calls:  # any other stop can leave calls that must not run
        calls = tuple(
            ToolCall(
                id=block.id,
                name=block.name,
                arguments=block.input if isinstance(block.input, dict) else {},
                arguments_valid=isinstance(block.input, dict),
            )
            for block in blocks
            if getattr(block, "type", None) == "tool_use"
        )
    if not text.strip() and not calls:
        raise LLMMalformedResponseError(f"The model returned neither text nor tool calls (stop reason {stop_reason}).")
    usage = getattr(response, "usage", None)
    input_tokens = sum(
        getattr(usage, name, None) or 0
        for name in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
    )
    return ChatResult(
        content=text,
        tool_calls=calls,
        # Cached input is billed below list price; counting it in full keeps the daily cap on the safe side.
        usage=Usage(input_tokens=input_tokens, output_tokens=getattr(usage, "output_tokens", None) or 0),
        finish_reason=_FINISH_REASONS.get(stop_reason or "", stop_reason),
        provider_state=blocks,
    )


class ClaudeChat:
    """`ChatModel` over the Claude Messages API."""

    def __init__(
        self,
        *,
        model: str,
        api_key: str,
        effort: str = "medium",
        timeout_s: float = 60.0,
        http_client: Any = None,
    ) -> None:
        self.model = model
        self.effort = effort if effort in EFFORT_LEVELS else "medium"
        # Claude Haiku has no server-side refusal fallback: the parameter is left out for it.
        self._fallbacks = not model.startswith("claude-haiku")
        options: dict[str, Any] = {"api_key": api_key, "timeout": timeout_s, "max_retries": 1}
        if http_client is not None:
            options["http_client"] = http_client
        self._client = anthropic.AsyncAnthropic(**options)

    def __repr__(self) -> str:  # never show the key
        return f"ClaudeChat(model={self.model!r}, effort={self.effort!r})"

    async def aclose(self) -> None:
        await self._client.close()

    async def complete(
        self,
        messages: Sequence[ChatMessage],
        *,
        tools: Sequence[ToolSpec] = (),
        allow_tool_calls: bool = True,
        max_tokens: int,
    ) -> ChatResult:
        system, wire = wire_messages(messages)
        request: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max(max_tokens, MIN_MAX_TOKENS),
            "messages": wire,
            "betas": BETAS if self._fallbacks else [BETAS[1]],
            "thinking": {"type": "adaptive", "block_binding": {"prefix_mismatch_behavior": "drop_block"}},
            "output_config": {"effort": self.effort},
            "cache_control": {"type": "ephemeral"},
        }
        if self._fallbacks:
            request["fallbacks"] = "default"
        if system:
            request["system"] = system
        if tools:
            # The tool list stays in the request when calls are not allowed: thinking blocks are bound
            # to it, and removing it would also break the prompt cache.
            request["tools"] = wire_tools(tools)
            request["tool_choice"] = {"type": "auto" if allow_tool_calls else "none"}
        try:
            response = await self._client.beta.messages.create(**request)
        except (anthropic.AuthenticationError, anthropic.PermissionDeniedError) as exc:
            raise LLMAuthError(f"The LLM provider rejected the credentials (HTTP {exc.status_code}).") from None
        except anthropic.RateLimitError:
            raise LLMRateLimitError("The LLM provider reported a rate or quota limit (HTTP 429).") from None
        except anthropic.APITimeoutError:
            raise LLMUnavailableError("The LLM provider did not answer (timeout).") from None
        except anthropic.APIConnectionError as exc:
            raise LLMUnavailableError(f"The LLM provider did not answer ({type(exc).__name__}).") from None
        except anthropic.APIStatusError as exc:
            logger.warning(
                "Claude API error: HTTP %s, type %s, request %s", exc.status_code, _error_type(exc), exc.request_id
            )
            if exc.status_code >= 500:
                raise LLMUnavailableError(f"The LLM provider did not answer (HTTP {exc.status_code}).") from None
            raise LLMRequestRejectedError(f"The LLM provider rejected the request (HTTP {exc.status_code}).") from None
        dropped = [
            entry for entry in getattr(response, "input_transformations", None) or []
            if getattr(entry, "type", None) == "thinking_dropped"
        ]
        if dropped:
            logger.warning("the Claude API dropped %d thinking block(s) that no longer matched the history", len(dropped))
        return parse_message(response, allow_tool_calls=allow_tool_calls)


def _error_type(exc: anthropic.APIStatusError) -> str:
    body = exc.body
    error = body.get("error") if isinstance(body, dict) else None
    return str(error.get("type")) if isinstance(error, dict) else "unknown"
