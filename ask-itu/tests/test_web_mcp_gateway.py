"""The MCP client of the web app (REQ-FN-401, SAD ADR-004, CR-02).

The SDK client is replaced by a fake here, so these tests need no server. The real client against
the real server is exercised by `tests/test_web_integration.py`.
"""

from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import anyio
import pytest
from mcp import ConnectionClosedError, MCPError, RequestTimeoutError, SessionNotFoundError
from mcp.types import Tool, ToolAnnotations

import web_app
from mcp_server.governance import SESSION_META_KEY as SERVER_SESSION_META_KEY
from test_web_support import SESSION, build_app, client_for, make_envelope, make_settings, run_turn, types_of
from web_app import mcp_gateway
from web_app.hero_prompts import HERO_PROMPTS
from web_app.main import create_app
from web_app.mcp_gateway import McpGateway, McpUnavailable, local_error_envelope
from web_app.tool_catalog import SESSION_META_KEY, TOOL_SUITES

pytestmark = pytest.mark.anyio

CLOSED_PORT_URL = "http://127.0.0.1:9/mcp"  # the discard port: nothing listens there


class FakeClient:
    """Stands in for mcp.Client. One instance per connection; `script` is shared between connections."""

    script: dict[str, Any] = {}
    instances: list[FakeClient] = []

    def __init__(self, url: str, **options: Any) -> None:
        self.url, self.options = url, options
        self.server_info = SimpleNamespace(name="one-itu-gateway", version="1.0.0")
        self.protocol_version = "2026-07-28"
        self.list_calls = 0
        self.tool_calls: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
        FakeClient.instances.append(self)

    async def __aenter__(self) -> FakeClient:
        if FakeClient.script.get("refuse_connection"):
            raise ConnectionError("connection refused")
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        return None

    async def list_tools(self) -> SimpleNamespace:
        self.list_calls += 1
        if failure := FakeClient.script.get("list_failure"):
            raise failure
        hints = ToolAnnotations(read_only_hint=True, destructive_hint=False, idempotent_hint=True, open_world_hint=False)
        tools = [
            Tool(name=name, title=name.title(), description=f"About {name}.", input_schema={"type": "object"}, annotations=hints)
            for name in TOOL_SUITES
        ]
        return SimpleNamespace(tools=tools)

    async def call_tool(self, name: str, arguments: dict[str, Any], *, meta: dict[str, Any]) -> SimpleNamespace:
        self.tool_calls.append((name, arguments, meta))
        failures = FakeClient.script.get("call_failures") or []
        if failures:
            raise failures.pop(0)
        content = FakeClient.script.get("structured_content", make_envelope({"ok": True}, anchors=["RR 5.430A"]))
        return SimpleNamespace(structured_content=content, is_error=bool(FakeClient.script.get("is_error")))


@pytest.fixture
async def gateway(monkeypatch: pytest.MonkeyPatch):
    FakeClient.script, FakeClient.instances = {}, []
    monkeypatch.setattr(mcp_gateway, "Client", FakeClient)
    instance = McpGateway("http://mcp.test/mcp", ready_timeout_s=0.3, catalog_ttl_s=60.0)
    async with anyio.create_task_group() as group:
        await group.start(instance.run)
        yield instance
        instance.close()
        group.cancel_scope.cancel()


def test_session_meta_key_matches_the_server():
    assert SESSION_META_KEY == SERVER_SESSION_META_KEY == "com.dalibenj/session"


def test_web_app_never_imports_the_server_or_opens_the_corpus():
    package = Path(web_app.__file__).parent
    for path in sorted(package.glob("*.py")):
        source = path.read_text(encoding="utf-8")
        imports = re.findall(r"^\s*(?:from|import)\s+([\w.]+)", source, flags=re.MULTILINE)
        assert not [name for name in imports if name.split(".")[0] in ("mcp_server", "ingest")], path.name
        assert "CorpusDB" not in source and "corpus_db" not in source and "open_corpus" not in source, path.name


async def test_client_is_long_lived_and_configured_for_streamable_http(gateway):
    await gateway.list_tools()
    await gateway.call_tool("resolve_rr_footnote", {"footnote_ids": ["5.430A"]}, session_id=SESSION)
    await gateway.call_tool("resolve_rr_footnote", {"footnote_ids": ["5.431"]}, session_id=SESSION)
    assert len(FakeClient.instances) == 1 and gateway.connects == 1
    client = FakeClient.instances[0]
    assert client.url == "http://mcp.test/mcp"
    assert client.options == {"read_timeout_seconds": 30.0, "keep_open_on_network_error": True}


async def test_every_call_carries_the_browser_session_id_in_meta(gateway):
    outcome = await gateway.call_tool("resolve_rr_footnote", {"footnote_ids": ["5.430A"]}, session_id="browser-abc-123")
    assert FakeClient.instances[0].tool_calls == [
        ("resolve_rr_footnote", {"footnote_ids": ["5.430A"]}, {"com.dalibenj/session": "browser-abc-123"})
    ]
    assert outcome.is_error is False and outcome.envelope["provenance"]["exact_anchors"] == ["RR 5.430A"]
    assert outcome.latency_ms >= 0


async def test_catalog_is_cached_briefly_and_refetched_on_request(gateway):
    first_catalog = await gateway.list_tools()
    assert await gateway.list_tools() is first_catalog and FakeClient.instances[0].list_calls == 1
    assert (first_catalog.server_name, first_catalog.server_version, first_catalog.protocol_version) == (
        "one-itu-gateway", "1.0.0", "2026-07-28",
    )
    assert [tool.name for tool in first_catalog.tools] == list(TOOL_SUITES)
    assert first_catalog.tools[0].annotations["readOnlyHint"] is True
    await gateway.list_tools(refresh=True)
    assert FakeClient.instances[0].list_calls == 2

    gateway.catalog_ttl_s = 0.0
    await gateway.list_tools(refresh=True)
    await gateway.list_tools()  # expired at once
    assert FakeClient.instances[0].list_calls == 4


async def test_catalog_is_refetched_after_a_reconnect(gateway):
    await gateway.list_tools()
    FakeClient.script["call_failures"] = [SessionNotFoundError(-32001, "session not found")]
    outcome = await gateway.call_tool("resolve_rr_footnote", {"footnote_ids": ["5.430A"]}, session_id=SESSION)

    assert outcome.is_error is False  # the call was repeated on the new connection
    assert gateway.connects == 2 and len(FakeClient.instances) == 2
    await gateway.list_tools()
    assert FakeClient.instances[1].list_calls == 1


async def test_a_dropped_request_is_retried_once_then_reported_as_unavailable(gateway):
    FakeClient.script["call_failures"] = [ConnectionClosedError(-32000, "closed")]
    outcome = await gateway.call_tool("resolve_rr_footnote", {"footnote_ids": ["5.430A"]}, session_id=SESSION)
    assert outcome.is_error is False and len(FakeClient.instances[0].tool_calls) == 2

    FakeClient.script["call_failures"] = [ConnectionClosedError(-32000, "closed"), ConnectionClosedError(-32000, "closed")]
    with pytest.raises(McpUnavailable):
        await gateway.call_tool("resolve_rr_footnote", {"footnote_ids": ["5.430A"]}, session_id=SESSION)
    assert len(FakeClient.instances) == 1  # keep_open_on_network_error: the same client stays in use


@pytest.mark.parametrize(
    ("failure", "code"),
    [
        (RequestTimeoutError(-32001, "timed out"), "MCP_TIMEOUT"),
        (MCPError(-32602, "invalid params: internal detail"), "MCP_PROTOCOL_ERROR"),
        (RuntimeError("output schema mismatch: internal detail"), "BAD_TOOL_OUTPUT"),
    ],
)
async def test_call_failures_become_error_envelopes_without_internals(gateway, failure, code):
    FakeClient.script["call_failures"] = [failure]
    outcome = await gateway.call_tool("resolve_rr_footnote", {"footnote_ids": ["5.430A"]}, session_id=SESSION)
    assert outcome.is_error is True and outcome.envelope["error"]["code"] == code
    assert "internal detail" not in str(outcome.envelope)
    assert outcome.envelope["data"] is None and outcome.envelope["provenance"]["exact_anchors"] == []


@pytest.mark.parametrize("content", [None, {"data": {}}, "text"])
async def test_a_result_without_an_envelope_is_an_error(gateway, content):
    FakeClient.script["structured_content"] = content
    outcome = await gateway.call_tool("resolve_rr_footnote", {"footnote_ids": ["5.430A"]}, session_id=SESSION)
    assert outcome.is_error is True and outcome.envelope["error"]["code"] == "BAD_TOOL_OUTPUT"


async def test_tool_level_error_envelopes_pass_through(gateway):
    envelope = make_envelope(None, verification="NOT_FOUND", error={"code": "VALIDATION_ERROR", "message": "bad input"})
    FakeClient.script.update(structured_content=envelope, is_error=True)
    outcome = await gateway.call_tool("resolve_rr_footnote", {}, session_id=SESSION)
    assert outcome.is_error is True and outcome.envelope == envelope


async def test_tools_list_failure_is_unavailable(gateway):
    FakeClient.script["list_failure"] = MCPError(-32603, "internal error")
    with pytest.raises(McpUnavailable):
        await gateway.list_tools()


def test_local_error_envelope_has_the_envelope_shape():
    envelope = local_error_envelope("MCP_TIMEOUT", "No answer.")
    assert set(envelope) == {"data", "truncated", "total_available", "provenance", "notices", "error"}
    assert envelope["error"]["code"] == "MCP_TIMEOUT" and envelope["provenance"]["verification_status"] == "NOT_FOUND"


async def test_unreachable_server_does_not_block_startup_and_raises_unavailable():
    gateway = McpGateway(CLOSED_PORT_URL, ready_timeout_s=0.3)
    async with anyio.create_task_group() as group:
        with anyio.fail_after(10):
            await group.start(gateway.run)  # returns after the first failed attempt
            with pytest.raises(McpUnavailable):
                await gateway.list_tools()
            with pytest.raises(McpUnavailable):
                await gateway.call_tool("resolve_rr_footnote", {"footnote_ids": ["5.430A"]}, session_id=SESSION)
        gateway.close()
        group.cancel_scope.cancel()


async def test_app_with_its_own_gateway_degrades_cleanly_while_mcp_is_down(tmp_path):
    settings = make_settings(tmp_path, mcp_url=CLOSED_PORT_URL, llm_api_key="")

    async def no_health() -> None:
        return None

    app = create_app(settings, static_dir=None, mcp_health=no_health, answer_chunk_delay_s=0.0)
    hero = HERO_PROMPTS[0]
    with anyio.fail_after(30):
        async with app.router.lifespan_context(app), client_for(app) as client:
            tools = await client.get("/api/tools")
            health = await client.get("/health")
            config = await client.get("/api/config")
            _, events = await run_turn(app, hero.prompt, prompt_id=hero.id)
    assert tools.status_code == 503 and tools.json()["error"]["code"] == "MCP_UNAVAILABLE"
    assert health.status_code == 503 and health.json()["mcp"]["reachable"] is False
    assert config.status_code == 200 and config.json()["corpus"] is None
    assert types_of(events)[-1] == "done" and "error" not in types_of(events)  # the replay needs no MCP server


async def test_fake_gateway_app_does_not_start_a_client(tmp_path):
    app, gateway, _ = build_app(tmp_path)
    async with app.router.lifespan_context(app), client_for(app) as client:
        assert (await client.get("/api/tools")).status_code == 200
    assert gateway.list_calls == 1
