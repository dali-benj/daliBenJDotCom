"""Tool execution for one turn: MCP calls, trace events, anchors, graph updates, degradation notices.

Shared by the LLM orchestrator and the scripted synthesis, so both produce the same `tool_start`,
`tool_result`, `graph_update` and `status` events (REQ-FN-402, REQ-UI-006, SAD VC-04.1 step 5).
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import anyio

from .citations import AnchorIndex
from .events import StatusLevel, StatusSource, TurnEvents
from .mcp_gateway import McpUnavailable, ToolGateway, ToolOutcome, local_error_envelope
from .tool_catalog import GRAPH_TOOL, GRAPH_TRIGGER_TOOLS, Suite, suite_of

Initiator = Literal["llm", "orchestrator", "script"]

MAX_TOOL_CALLS_PER_TURN = 12
MAX_PARALLEL_TOOL_CALLS = 4
MAX_GRAPH_SEEDS = 10  # the tool accepts at most 10 documents

_SOURCE_LABELS: dict[str, tuple[StatusSource, str]] = {
    "ITU_DATAHUB_V2": ("ITU_DATAHUB_V2", "The ITU DataHub API"),
    "WB_DATA360_ITU_DH": ("WB_DATA360_ITU_DH", "The World Bank Data360 mirror of the ITU dataset"),
    "IETF_DATATRACKER_V1": ("IETF_DATATRACKER_V1", "The IETF Datatracker API"),
}
_UPSTREAM_ERRORS = frozenset({"UPSTREAM_UNAVAILABLE", "UPSTREAM_TIMEOUT"})


@dataclass(frozen=True)
class ToolRequest:
    tool: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class ToolRecord:
    call_id: str
    tool: str
    suite: Suite
    arguments: dict[str, Any]
    envelope: dict[str, Any]
    is_error: bool
    latency_ms: float
    initiated_by: Initiator

    @property
    def data(self) -> dict[str, Any]:
        data = self.envelope.get("data")
        return data if isinstance(data, dict) else {}

    @property
    def error_code(self) -> str | None:
        return (self.envelope.get("error") or {}).get("code")


@dataclass(frozen=True)
class Degradation:
    level: StatusLevel
    source: StatusSource
    code: str
    message: str


def _saved_on(fetched_utc: object) -> str:
    """ "2026-12-29T10:15:00Z" as "2026-12-29 at 10:15 UTC"; anything else unchanged."""
    text = str(fetched_utc or "an unknown date")
    if len(text) >= 16 and text[10] == "T":
        return f"{text[:10]} at {text[11:16]} UTC"
    return text


def envelope_bytes(envelope: dict[str, Any]) -> int:
    return len(json.dumps(envelope, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))


def degradation_of(record: ToolRecord) -> Degradation | None:
    """The status notice a tool result calls for, naming the data source that degraded (REQ-UI-006)."""
    provenance = record.envelope.get("provenance") or {}
    system = provenance.get("source_system")
    source, label = _SOURCE_LABELS.get(system, ("MCP", "The MCP server"))
    code = record.error_code
    if code == "MCP_UNAVAILABLE":
        return Degradation("error", "MCP", code, "The gateway's data service is not reachable, so no record can be looked up right now.")
    if code in _UPSTREAM_ERRORS:
        return Degradation(
            "warning", source, code,
            f"{label} did not answer and no saved copy exists, so part of the answer may be missing. "
            "The other sources are not affected.",
        )
    if code in {"CORPUS_UNAVAILABLE", "INTERNAL_ERROR", "MCP_TIMEOUT", "MCP_PROTOCOL_ERROR", "BAD_TOOL_OUTPUT"}:
        return Degradation("warning", "MCP", code, "One lookup failed inside the gateway, so part of the answer may be missing.")
    if provenance.get("cache_status") == "STALE_FALLBACK":
        return Degradation(
            "warning", source, "STALE_FALLBACK",
            f"{label} did not answer. The answer uses a copy saved on "
            f"{_saved_on(provenance.get('edition_or_fetched_utc'))}, which may be out of date.",
        )
    if system == "WB_DATA360_ITU_DH" and code is None:
        refused = any("could not be used" in notice for notice in record.envelope.get("notices") or [])
        if refused:
            return Degradation(
                "warning", "WB_DATA360_ITU_DH", "DATA360_MIRROR",
                "The ITU DataHub API did not serve this request. The figures come from the World Bank Data360 "
                "mirror of the same ITU dataset.",
            )
        return Degradation(
            "info", "WB_DATA360_ITU_DH", "DATA360_MIRROR",
            "ICT indicators are read from the World Bank Data360 mirror of the ITU DataHub dataset.",
        )
    return None


def graph_seeds(records: Sequence[ToolRecord]) -> list[str]:
    """Document ids named in this turn's trace and conflict calls, in call order, without repeats."""
    seeds: list[str] = []
    for record in records:
        if record.tool not in GRAPH_TRIGGER_TOOLS:
            continue
        named = record.arguments.get("doc_ids") or [record.arguments.get("doc_id")]
        for doc_id in named:
            if isinstance(doc_id, str) and doc_id.strip() and doc_id not in seeds:
                seeds.append(doc_id)
    return seeds[:MAX_GRAPH_SEEDS]


class ToolSession:
    """Runs the tool calls of one turn over MCP and reports them as events."""

    def __init__(
        self,
        gateway: ToolGateway,
        events: TurnEvents,
        session_id: str,
        *,
        max_calls: int = MAX_TOOL_CALLS_PER_TURN,
        max_parallel: int = MAX_PARALLEL_TOOL_CALLS,
    ) -> None:
        self._gateway = gateway
        self._events = events
        self._session_id = session_id
        self._max_calls = max_calls
        self._parallel = anyio.Semaphore(max_parallel)
        self._started = 0
        self._notified: set[tuple[str, str]] = set()
        self.records: list[ToolRecord] = []
        self.anchors = AnchorIndex()

    @property
    def calls_left(self) -> int:
        return max(0, self._max_calls - self._started)

    async def call(self, tool: str, arguments: dict[str, Any], initiated_by: Initiator) -> ToolRecord:
        """One MCP tool call with its `tool_start` and `tool_result` events. Never raises for tool failures."""
        suite = suite_of(tool)
        if suite is None:
            raise ValueError(f"{tool} is not a tool of this gateway")
        self._started += 1
        call_id = f"c{self._started}"
        await self._events.emit(
            "tool_start",
            {"call_id": call_id, "tool": tool, "suite": suite, "arguments": arguments, "initiated_by": initiated_by},
        )
        async with self._parallel:
            started = anyio.current_time()
            try:
                outcome = await self._gateway.call_tool(tool, arguments, session_id=self._session_id)
            except McpUnavailable:
                outcome = ToolOutcome(
                    local_error_envelope("MCP_UNAVAILABLE", "The MCP server is not reachable; the tool was not called."),
                    True,
                    round((anyio.current_time() - started) * 1000, 2),
                )
        record = ToolRecord(
            call_id, tool, suite, arguments, outcome.envelope, outcome.is_error, outcome.latency_ms, initiated_by
        )
        self.records.append(record)
        self.anchors.add_result(call_id, tool, record.envelope, record.arguments)
        await self._report(record)
        return record

    async def call_many(self, requests: Sequence[ToolRequest], initiated_by: Initiator) -> list[ToolRecord]:
        """Run independent calls concurrently (bounded). Results come back in request order."""
        results: list[ToolRecord | None] = [None] * len(requests)

        async def run(position: int, request: ToolRequest) -> None:
            results[position] = await self.call(request.tool, request.arguments, initiated_by)

        async with anyio.create_task_group() as group:
            for position, request in enumerate(requests):
                group.start_soon(run, position, request)
        return [record for record in results if record is not None]

    async def ensure_graph(self) -> ToolRecord | None:
        """Make the graph pane reflect the standards discussed (SAD VC-04.1 step 5).

        When the turn traced references or detected conflicts but never asked for the subgraph, the
        orchestrator asks for it itself, for the same documents. The call is labelled as such.
        """
        if any(record.tool == GRAPH_TOOL for record in self.records):
            return None
        seeds = graph_seeds(self.records)
        if not seeds:
            return None
        return await self.call(GRAPH_TOOL, {"doc_ids": seeds, "depth": 1}, "orchestrator")

    async def _report(self, record: ToolRecord) -> None:
        provenance = record.envelope.get("provenance") or {}
        await self._events.emit(
            "tool_result",
            {
                "call_id": record.call_id,
                "tool": record.tool,
                "suite": record.suite,
                "latency_ms": record.latency_ms,
                "is_error": record.is_error,
                "cache_status": provenance.get("cache_status"),
                "verification_status": provenance.get("verification_status"),
                "truncated": bool(record.envelope.get("truncated")),
                "envelope_bytes": envelope_bytes(record.envelope),
                "envelope": record.envelope,
            },
        )
        if record.tool == GRAPH_TOOL and not record.is_error and record.data.get("nodes"):
            await self._events.emit("graph_update", {"call_id": record.call_id, "graph": record.data})
        notice = degradation_of(record)
        if notice is not None and (notice.source, notice.code) not in self._notified:
            self._notified.add((notice.source, notice.code))
            await self._events.status(notice.level, notice.source, notice.code, notice.message)
