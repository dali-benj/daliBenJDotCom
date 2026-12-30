"""Shared helpers for the web app tests: a fake MCP gateway, a scripted fake model, SSE parsing, a raw ASGI client.

No test lives here. The fake gateway answers from `tests/fixtures/web/tool_results.json`, which holds
real envelopes recorded from the MCP server (see the README in that folder).
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any
from urllib.parse import unquote

import anyio
import httpx

from one_itu_common.config import Settings, load_settings
from one_itu_common.db import RuntimeDB
from web_app.llm_adapter import ChatMessage, ChatResult, ToolCall, ToolSpec, Usage
from web_app.main import create_app
from web_app.mcp_gateway import McpUnavailable, ToolCatalog, ToolInfo, ToolOutcome
from web_app.replays import SEED_DIR, ReplayPace
from web_app.tool_catalog import TOOL_SUITES

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "web"
SECRET_KEY = "sk-test-SECRET-0123456789abcdef"
SESSION = "test-session-0001"


def load_tool_results() -> list[dict[str, Any]]:
    return json.loads((FIXTURES / "tool_results.json").read_text(encoding="utf-8"))


def recorded_envelope(tool: str, **argument_filter: Any) -> dict[str, Any]:
    """A deep copy of the first recorded envelope of `tool` whose arguments contain `argument_filter`."""
    for item in load_tool_results():
        if item["tool"] == tool and all(item["arguments"].get(key) == value for key, value in argument_filter.items()):
            return json.loads(json.dumps(item["envelope"]))
    raise KeyError(tool)


def make_envelope(
    data: dict[str, Any] | None = None,
    *,
    anchors: Sequence[str] = (),
    source: str = "ITU_RR_2024",
    cache: str = "LOCAL_CORPUS",
    verification: str = "VERIFIED_EXACT",
    error: dict[str, Any] | None = None,
    notices: Sequence[str] = (),
) -> dict[str, Any]:
    return {
        "data": data,
        "truncated": False,
        "total_available": None,
        "provenance": {
            "source_system": source,
            "document_or_endpoint": "test",
            "edition_or_fetched_utc": "2026-12-29T00:00:00Z",
            "exact_anchors": list(anchors),
            "cache_status": cache,
            "verification_status": verification,
        },
        "notices": list(notices),
        "error": error,
    }


class FakeGateway:
    """Stands in for McpGateway. Answers from recorded envelopes; records every call it receives."""

    def __init__(self, *, down: bool = False, delay_s: float = 0.0) -> None:
        self.down = down
        self.delay_s = delay_s
        self.calls: list[tuple[str, dict[str, Any], str]] = []
        self.overrides: dict[str, dict[str, Any]] = {}
        self.running = 0
        self.max_running = 0
        self.list_calls = 0

    async def list_tools(self, *, refresh: bool = False) -> ToolCatalog:
        if self.down:
            raise McpUnavailable("down")
        self.list_calls += 1
        tools = tuple(
            ToolInfo(
                name=name,
                title=name.replace("_", " ").title(),
                description=f"Description of {name}.",
                input_schema={"type": "object", "properties": {}},
                annotations={"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True},
            )
            for name in TOOL_SUITES
        )
        return ToolCatalog("one-itu-gateway", "1.0.0", "2026-07-28", tools)

    async def call_tool(self, name: str, arguments: dict[str, Any], *, session_id: str) -> ToolOutcome:
        if self.down:
            raise McpUnavailable("down")
        self.calls.append((name, arguments, session_id))
        self.running += 1
        self.max_running = max(self.max_running, self.running)
        try:
            await anyio.sleep(self.delay_s)
        finally:
            self.running -= 1
        envelope = self.overrides.get(name) or self._recorded(name, arguments)
        return ToolOutcome(envelope, envelope.get("error") is not None, 1.5)

    def _recorded(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        candidates = [item for item in load_tool_results() if item["tool"] == name]
        exact = [item for item in candidates if item["arguments"] == arguments]
        if exact or candidates:
            return json.loads(json.dumps((exact or candidates)[0]["envelope"]))
        return make_envelope({"message": "Outside the v1 corpus."}, verification="NOT_FOUND")


Step = ChatResult | Exception | Callable[[Sequence[ChatMessage]], ChatResult]


class ScriptedModel:
    """A fake ChatModel: returns the scripted results in order and keeps what it was sent."""

    model = "fake-model-1"

    def __init__(self, steps: Sequence[Step]) -> None:
        self._steps = list(steps)
        self.requests: list[dict[str, Any]] = []

    async def complete(
        self,
        messages: Sequence[ChatMessage],
        *,
        tools: Sequence[ToolSpec] = (),
        allow_tool_calls: bool = True,
        max_tokens: int,
    ) -> ChatResult:
        self.requests.append(
            {"messages": list(messages), "tools": list(tools), "allow_tool_calls": allow_tool_calls, "max_tokens": max_tokens}
        )
        if not self._steps:
            raise AssertionError("the scripted model was asked for more rounds than the test provides")
        step = self._steps.pop(0)
        if isinstance(step, Exception):
            raise step
        return step(messages) if callable(step) else step


def tool_round(*calls: tuple[str, dict[str, Any]], usage: tuple[int, int] = (100, 20)) -> ChatResult:
    return ChatResult(
        content="",
        tool_calls=tuple(ToolCall(id=f"call_{n}", name=name, arguments=args) for n, (name, args) in enumerate(calls)),
        usage=Usage(*usage),
        finish_reason="tool_calls",
    )


def answer(text: str, usage: tuple[int, int] = (200, 50)) -> ChatResult:
    return ChatResult(content=text, tool_calls=(), usage=Usage(*usage), finish_reason="stop")


def make_settings(tmp_path: Path, **overrides: Any) -> Settings:
    base = replace(
        load_settings(),
        runtime_db=tmp_path / "runtime.db",
        root_path="",
        llm_provider="openai",  # these tests describe an OpenAI-compatible endpoint with no price list
        llm_usd_per_mtok_input=0.0,
        llm_usd_per_mtok_output=0.0,
        llm_base_url="https://llm.example/v1",
        llm_model="fake-model-1",
        llm_api_key=SECRET_KEY,
        cors_allow_origin="https://dalibenj.com",
        public_base_url="https://dalibenj.com/portfolio/ask-itu",
    )
    return replace(base, **overrides)


async def healthy_mcp() -> dict[str, Any]:
    return {"status": "ok", "corpus": {"ok": True, "rr_footnotes": 27, "built_utc": "2026-12-29T21:10:30Z"}}


def build_app(
    tmp_path: Path,
    *,
    gateway: FakeGateway | None = None,
    model: Any = None,
    settings: Settings | None = None,
    static_dir: Path | None = None,
    seed_dir: Path = SEED_DIR,
    **kwargs: Any,
):
    """The app with fakes. Returns (app, gateway, runtime_db)."""
    settings = settings or make_settings(tmp_path)
    gateway = gateway or FakeGateway()
    database = RuntimeDB(settings.runtime_db)
    app = create_app(
        settings,
        gateway=gateway,
        model=model,
        runtime_db=database,
        static_dir=static_dir,
        mcp_health=kwargs.pop("mcp_health", healthy_mcp),
        seed_dir=seed_dir,
        replay_pace=ReplayPace.instant(),
        answer_chunk_delay_s=0.0,
        **kwargs,
    )
    return app, gateway, database


def client_for(app: Any, base_url: str = "http://testserver") -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=base_url)


def parse_sse(text: str) -> list[tuple[str, dict[str, Any]]]:
    """[(event type, data)] of an SSE body. Comment lines (pings) are skipped."""
    events = []
    for block in text.split("\n\n"):
        lines = [line for line in block.split("\n") if line and not line.startswith(":")]
        if not lines:
            continue
        assert lines[0].startswith("event: ") and lines[1].startswith("data: ") and len(lines) == 2, block
        events.append((lines[0][7:], json.loads(lines[1][6:])))
    return events


async def run_turn(app: Any, prompt: str, *, prompt_id: str | None = None, force_replay: bool = False, headers: dict[str, str] | None = None):
    """POST one chat turn and return (response, events)."""
    body = {"prompt": prompt, "prompt_id": prompt_id, "session_id": SESSION, "force_replay": force_replay}
    async with client_for(app) as client:
        response = await client.post("/api/chat/stream", json=body, headers=headers or {})
    events = parse_sse(response.text) if response.headers.get("content-type", "").startswith("text/event-stream") else []
    return response, events


def types_of(events: Sequence[tuple[str, dict[str, Any]]]) -> list[str]:
    return [event_type for event_type, _ in events]


def answer_text(events: Sequence[tuple[str, dict[str, Any]]]) -> str:
    return "".join(data["text"] for event_type, data in events if event_type == "answer_token")


def first(events: Sequence[tuple[str, dict[str, Any]]], event_type: str) -> dict[str, Any]:
    return next(data for kind, data in events if kind == event_type)


def all_of(events: Sequence[tuple[str, dict[str, Any]]], event_type: str) -> list[dict[str, Any]]:
    return [data for kind, data in events if kind == event_type]


@dataclass
class RawExchange:
    """What one raw ASGI request produced: status, headers and every body chunk with its arrival time."""

    status: int = 0
    headers: dict[str, str] = field(default_factory=dict)
    chunks: list[tuple[float, bytes]] = field(default_factory=list)

    @property
    def body(self) -> bytes:
        return b"".join(chunk for _, chunk in self.chunks)


async def raw_request(
    app: Any,
    method: str,
    target: str,
    *,
    headers: dict[str, str] | None = None,
    body: bytes = b"",
    disconnect_when: Callable[[bytes], bool] | None = None,
    timeout_s: float = 10.0,
) -> RawExchange:
    """Drive the ASGI app directly. Unlike the httpx transport this keeps the path as sent (dot segments
    included), records when each chunk arrives, and can disconnect in the middle of a stream."""
    path, _, query = target.partition("?")
    exchange = RawExchange()
    started = time.perf_counter()
    disconnected = anyio.Event()
    request_sent = False

    async def receive() -> dict[str, Any]:
        nonlocal request_sent
        if not request_sent:
            request_sent = True
            return {"type": "http.request", "body": body, "more_body": False}
        await disconnected.wait()
        return {"type": "http.disconnect"}

    async def send(message: dict[str, Any]) -> None:
        if message["type"] == "http.response.start":
            exchange.status = message["status"]
            exchange.headers = {name.decode().lower(): value.decode() for name, value in message["headers"]}
            return
        chunk = message.get("body", b"")
        exchange.chunks.append((time.perf_counter() - started, chunk))
        if not message.get("more_body") or (disconnect_when is not None and disconnect_when(chunk)):
            disconnected.set()

    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": unquote(path),
        "raw_path": path.encode(),
        "query_string": query.encode(),
        "root_path": "",
        "headers": [(name.lower().encode(), value.encode()) for name, value in (headers or {}).items()],
        "client": ("127.0.0.1", 50000),
        "server": ("testserver", 80),
    }
    with anyio.fail_after(timeout_s):
        await app(scope, receive, send)
    return exchange
