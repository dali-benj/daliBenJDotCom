"""The web app's only path to the data: a standard MCP client over Streamable HTTP (REQ-FN-401, ADR-004, CR-02).

Nothing here imports the server's tool modules or opens corpus.db. The playground reaches the 13
tools exactly as an external MCP client does, so the trace pane shows real discovery, real latency
and real provenance envelopes.

One `mcp.Client` lives for the whole process. The SDK requires a client to be entered and exited
in the same task, so one background task (`McpGateway.run`) owns it and reconnects with backoff.
With `keep_open_on_network_error=True` a server restart costs the calls made while it is down and
nothing else: the same client works again afterwards.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any, Protocol

import anyio
from mcp import Client, ConnectionClosedError, MCPError, RequestTimeoutError, SessionNotFoundError

from .tool_catalog import SESSION_META_KEY

logger = logging.getLogger("one_itu.web.mcp")


class McpUnavailable(Exception):
    """The MCP server cannot be reached. Callers turn it into HTTP 503 or a status event."""


@dataclass(frozen=True)
class ToolInfo:
    name: str
    title: str | None
    description: str
    input_schema: dict[str, Any]
    annotations: dict[str, bool]


@dataclass(frozen=True)
class ToolCatalog:
    server_name: str
    server_version: str
    protocol_version: str
    tools: tuple[ToolInfo, ...]


@dataclass(frozen=True)
class ToolOutcome:
    """One finished `tools/call`: the Governance & Provenance Envelope and the round-trip time seen by the client."""

    envelope: dict[str, Any]
    is_error: bool
    latency_ms: float


class ToolGateway(Protocol):
    """What the orchestrator needs from MCP. `McpGateway` is the real one; tests pass a fake."""

    async def list_tools(self, *, refresh: bool = False) -> ToolCatalog: ...

    async def call_tool(self, name: str, arguments: dict[str, Any], *, session_id: str) -> ToolOutcome: ...


def local_error_envelope(code: str, message: str, *, hint: str | None = None) -> dict[str, Any]:
    """An envelope-shaped error for failures that happen before the server could build one."""
    return {
        "data": None,
        "truncated": False,
        "total_available": None,
        "provenance": {
            "source_system": "ONE_ITU_GATEWAY",
            "document_or_endpoint": "web-app MCP client",
            "edition_or_fetched_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "exact_anchors": [],
            "cache_status": "LIVE",
            "verification_status": "NOT_FOUND",
        },
        "notices": [],
        "error": {"code": code, "message": message, "details": [], "hint": hint},
    }


def _annotations(tool: Any) -> dict[str, bool]:
    hints = tool.annotations.model_dump(by_alias=True, exclude_none=True) if tool.annotations else {}
    return {
        "readOnlyHint": bool(hints.get("readOnlyHint", False)),
        "destructiveHint": bool(hints.get("destructiveHint", True)),
        "idempotentHint": bool(hints.get("idempotentHint", False)),
    }


class McpGateway:
    """Long-lived MCP client with reconnect and a short-lived tool catalog cache."""

    def __init__(
        self,
        url: str,
        *,
        read_timeout_s: float = 30.0,
        ready_timeout_s: float = 2.5,
        catalog_ttl_s: float = 60.0,
    ) -> None:
        self.url = url
        self.read_timeout_s = read_timeout_s
        self.ready_timeout_s = ready_timeout_s
        self.catalog_ttl_s = catalog_ttl_s
        self.connects = 0
        self._client: Client | None = None
        self._ready = anyio.Event()
        self._reconnect = anyio.Event()
        self._closing = False
        self._catalog: ToolCatalog | None = None
        self._catalog_expires = 0.0
        self._catalog_connect = -1

    # ---- connection owner ----------------------------------------------------------------

    async def run(self, *, task_status: anyio.abc.TaskStatus[None] = anyio.TASK_STATUS_IGNORED) -> None:
        """Owns the client until `close()`. Never raises: an unreachable server only delays readiness."""
        started, delay = False, 0.2
        while not self._closing:
            try:
                async with Client(
                    self.url, read_timeout_seconds=self.read_timeout_s, keep_open_on_network_error=True
                ) as client:
                    self._client, self.connects, delay = client, self.connects + 1, 0.2
                    self._reconnect = anyio.Event()
                    self._ready.set()
                    if not started:
                        task_status.started()
                        started = True
                    await self._reconnect.wait()
            except* Exception as group:
                logger.warning("MCP connection failed (%s); retrying in %.1f s", type(group.exceptions[0]).__name__, delay)
            finally:
                self._client = None
                self._ready = anyio.Event()
            if not started:  # an unreachable MCP server must not block web-app startup
                task_status.started()
                started = True
            if not self._closing:
                await anyio.sleep(delay)
                delay = min(delay * 2, 5.0)

    def close(self) -> None:
        self._closing = True
        self._reconnect.set()

    def _force_reconnect(self) -> None:
        self._ready = anyio.Event()
        self._reconnect.set()

    async def _connected_client(self) -> Client:
        with anyio.move_on_after(self.ready_timeout_s):
            await self._ready.wait()
        if self._client is None:
            raise McpUnavailable("The MCP server is not reachable.")
        return self._client

    async def _request(self, method: str, *args: Any, **kwargs: Any) -> Any:
        """Run one client method. Retries once: every tool is read-only and idempotent."""
        for attempt in (1, 2):
            client = await self._connected_client()
            try:
                return await getattr(client, method)(*args, **kwargs)
            except SessionNotFoundError:  # a stateful 2025-era server restarted: a new client is required
                self._force_reconnect()
            except ConnectionClosedError:  # this request failed; the client itself stays usable
                self._catalog = None
                if attempt == 1:
                    await anyio.sleep(0.3)
        raise McpUnavailable("The MCP server is not reachable.")

    # ---- discovery -----------------------------------------------------------------------

    async def list_tools(self, *, refresh: bool = False) -> ToolCatalog:
        """`tools/list`, cached for `catalog_ttl_s` and refetched after every reconnect."""
        now = time.monotonic()
        fresh = self._catalog is not None and now < self._catalog_expires and self._catalog_connect == self.connects
        if fresh and not refresh:
            return self._catalog  # type: ignore[return-value]
        try:
            listed = await self._request("list_tools")
        except (MCPError, RequestTimeoutError) as exc:
            raise McpUnavailable("The MCP server did not answer tools/list.") from exc
        client = self._client
        info = client.server_info if client is not None else None
        catalog = ToolCatalog(
            server_name=getattr(info, "name", None) or "unknown",
            server_version=getattr(info, "version", None) or "unknown",
            protocol_version=str(getattr(client, "protocol_version", "") or "unknown"),
            tools=tuple(
                ToolInfo(
                    name=tool.name,
                    title=tool.title,
                    description=tool.description or "",
                    input_schema=dict(tool.input_schema or {}),
                    annotations=_annotations(tool),
                )
                for tool in listed.tools
            ),
        )
        self._catalog, self._catalog_expires, self._catalog_connect = catalog, now + self.catalog_ttl_s, self.connects
        return catalog

    # ---- invocation ----------------------------------------------------------------------

    async def call_tool(self, name: str, arguments: dict[str, Any], *, session_id: str) -> ToolOutcome:
        """`tools/call`. Tool-level failures come back as error envelopes; only an unreachable server raises."""
        started = time.perf_counter()
        try:
            result = await self._request("call_tool", name, arguments, meta={SESSION_META_KEY: session_id})
        except RequestTimeoutError:
            envelope = local_error_envelope("MCP_TIMEOUT", f"{name} did not answer within {self.read_timeout_s:.0f} s.")
            return ToolOutcome(envelope, True, _elapsed_ms(started))
        except MCPError:
            logger.warning("MCP protocol error while calling %s", name)
            envelope = local_error_envelope("MCP_PROTOCOL_ERROR", f"The MCP server refused the call to {name}.")
            return ToolOutcome(envelope, True, _elapsed_ms(started))
        except RuntimeError:  # the SDK client rejects a result that does not match the tool's outputSchema
            logger.warning("MCP result of %s did not match its output schema", name)
            envelope = local_error_envelope("BAD_TOOL_OUTPUT", f"{name} returned a result that is not a valid envelope.")
            return ToolOutcome(envelope, True, _elapsed_ms(started))
        latency_ms = _elapsed_ms(started)
        envelope = result.structured_content
        if not isinstance(envelope, dict) or "provenance" not in envelope:
            envelope = local_error_envelope("BAD_TOOL_OUTPUT", f"{name} returned no provenance envelope.")
            return ToolOutcome(envelope, True, latency_ms)
        return ToolOutcome(envelope, bool(result.is_error) or envelope.get("error") is not None, latency_ms)


def _elapsed_ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 2)
