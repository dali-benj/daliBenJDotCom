"""Governance layer: the single choke point every MCP tool call passes through (SAD CR-01, ADR-005).

What it does for every `tools/call`, on every transport (stdio, Streamable HTTP, in-memory):

1. rejects unknown arguments and turns Pydantic validation failures into a structured,
   actionable error block (REQ-FN-002);
2. guarantees the result is a Governance & Provenance Envelope (REQ-FN-001);
3. truncates the envelope to the payload limit, 16 KB by default (REQ-FN-003);
4. writes one anonymized audit row to runtime.db (REQ-FN-004);
5. hides stack traces and raw upstream errors from the caller (REQ-FN-106).

Mechanism: `GovernedMCPServer` subclasses the SDK's `MCPServer` and overrides the public
`call_tool()` method, which the SDK's `tools/call` handler calls on both protocol legs.
The contract tests in tests/test_governance.py fail if a future SDK stops routing through it.

Tool authors (the suites) use only this from here:

    from mcp_server.governance import Envelope, Provenance, GatewayError, envelope

    @mcp.tool(title="...")
    async def my_tool(arg: Annotated[str, Field(...)]) -> Envelope:
        ...
        return envelope(data={...}, total_available=n, provenance=Provenance(...))

and raise `GatewayError(code, message, hint=..., provenance=...)` for expected failures.
"""

from __future__ import annotations

import hashlib
import json
import logging
import secrets
import time
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any, Literal

from mcp import MCPError
from mcp.server import MCPServer
from mcp.server.mcpserver import Context
from mcp.server.mcpserver.exceptions import ToolError, UnexpectedToolError
from mcp.types import CallToolResult, InputRequiredResult, TextContent, ToolAnnotations
from pydantic import BaseModel, Field, ValidationError

from one_itu_common.db import RuntimeDB

logger = logging.getLogger("one_itu.governance")

# REQ-DC-003: applied to every registered tool.
READ_ONLY = ToolAnnotations(read_only_hint=True, destructive_hint=False, idempotent_hint=True)

SourceSystem = Literal[
    "ITU_DATAHUB_V2",        # api.datahub.itu.int/v2
    "WB_DATA360_ITU_DH",     # World Bank Data360 mirror of the ITU DataHub dataset (labelled fallback)
    "IETF_DATATRACKER_V1",   # datatracker.ietf.org/api/v1
    "ITU_RR_2024",           # Radio Regulations, Edition of 2024 (local corpus)
    "ITU_STANDARDS_GRAPH",   # normative citation graph of ingested Recommendations (local corpus)
    "ONE_ITU_GATEWAY",       # the gateway itself (validation and internal errors)
]
CacheStatus = Literal["LIVE", "CACHE_HIT", "LOCAL_CORPUS", "STALE_FALLBACK"]
VerificationStatus = Literal["VERIFIED_EXACT", "PARTIAL_MATCH", "NOT_FOUND"]

# Request `_meta` key the web playground uses to pass its per-browser session id.
SESSION_META_KEY = "com.dalibenj/session"
LATENCY_META_KEY = "com.dalibenj/latency_ms"

_STDIO_SESSION = f"stdio:{uuid.uuid4()}"  # stdio has exactly one client per server process
_PROCESS_SALT = secrets.token_hex(16)      # used when ONE_ITU_AUDIT_SALT is not set


# --------------------------------------------------------------------------------------
# Envelope (REQ-FN-001)
# --------------------------------------------------------------------------------------


class Provenance(BaseModel):
    """Where the data came from and how far it can be trusted."""

    source_system: SourceSystem
    document_or_endpoint: str = Field(description="Exact API path, or Recommendation / Article identifier")
    edition_or_fetched_utc: str = Field(description="Document edition date, or ISO 8601 UTC retrieval time")
    exact_anchors: list[str] = Field(
        default_factory=list,
        description="Verifiable anchors: URLs, indicator codes, footnote numbers, page or clause references",
    )
    cache_status: CacheStatus
    verification_status: VerificationStatus


class ErrorBlock(BaseModel):
    code: str = Field(description="Stable machine-readable code, e.g. VALIDATION_ERROR, UPSTREAM_UNAVAILABLE")
    message: str
    details: list[dict[str, Any]] = Field(default_factory=list)
    hint: str | None = None


class Envelope(BaseModel):
    """Governance & Provenance Envelope. Return type of every tool; published as each tool's outputSchema."""

    data: dict[str, Any] | None
    truncated: bool = False
    total_available: int | None = Field(
        default=None, description="Number of records available before truncation or limiting"
    )
    provenance: Provenance
    notices: list[str] = Field(
        default_factory=list, description="Human-readable notes: degradation, truncation, scope limits"
    )
    error: ErrorBlock | None = None


def utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def envelope(
    *,
    data: dict[str, Any] | None,
    provenance: Provenance,
    total_available: int | None = None,
    notices: list[str] | None = None,
) -> Envelope:
    """Build a success (or NOT_FOUND) envelope."""
    return Envelope(data=data, total_available=total_available, provenance=provenance, notices=notices or [])


def gateway_provenance(endpoint: str = "governance") -> Provenance:
    return Provenance(
        source_system="ONE_ITU_GATEWAY",
        document_or_endpoint=endpoint,
        edition_or_fetched_utc=utc_now(),
        exact_anchors=[],
        cache_status="LOCAL_CORPUS",
        verification_status="NOT_FOUND",
    )


class GatewayError(ToolError):
    """An expected, sanitized tool failure. The governance layer turns it into an error envelope.

    `code` examples: VALIDATION_ERROR, UPSTREAM_UNAVAILABLE, CORPUS_UNAVAILABLE, NOT_IN_CORPUS.
    `status_code` is an HTTP-like number written to the audit log (400, 404, 502, 503 ...).
    Never put raw upstream bodies or stack traces in `message`.
    """

    def __init__(
        self,
        code: str,
        message: str,
        *,
        hint: str | None = None,
        details: list[dict[str, Any]] | None = None,
        provenance: Provenance | None = None,
        status_code: int = 400,
        notices: list[str] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.hint = hint
        self.details = details or []
        self.provenance = provenance
        self.status_code = status_code
        self.notices = notices or []


def error_envelope(
    code: str,
    message: str,
    *,
    details: list[dict[str, Any]] | None = None,
    hint: str | None = None,
    provenance: Provenance | None = None,
    notices: list[str] | None = None,
) -> dict[str, Any]:
    prov = provenance or gateway_provenance()
    if prov.verification_status != "NOT_FOUND":
        prov = prov.model_copy(update={"verification_status": "NOT_FOUND"})
    return Envelope(
        data=None,
        provenance=prov,
        notices=notices or [],
        error=ErrorBlock(code=code, message=message, details=details or [], hint=hint),
    ).model_dump(mode="json")


# --------------------------------------------------------------------------------------
# Truncation (REQ-FN-003)
# --------------------------------------------------------------------------------------


def serialized_size(obj: Any) -> int:
    return len(json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))


def _find_lists(node: Any, path: tuple[str | int, ...] = (), depth: int = 0) -> list[tuple[tuple, list]]:
    """All lists reachable inside `data`, up to 4 levels deep, with the path to each."""
    found: list[tuple[tuple, list]] = []
    if depth > 4:
        return found
    if isinstance(node, dict):
        for key, value in node.items():
            if isinstance(value, list):
                found.append(((*path, key), value))
            found.extend(_find_lists(value, (*path, key), depth + 1))
    elif isinstance(node, list):
        for i, value in enumerate(node[:50]):
            if isinstance(value, (dict, list)):
                found.extend(_find_lists(value, (*path, i), depth + 1))
    return found


def _set_path(root: Any, path: tuple, value: Any) -> None:
    node = root
    for part in path[:-1]:
        node = node[part]
    node[path[-1]] = value


def _shorten_strings(node: Any, max_len: int) -> Any:
    if isinstance(node, str) and len(node) > max_len:
        return node[:max_len] + " …[truncated]"
    if isinstance(node, dict):
        return {k: _shorten_strings(v, max_len) for k, v in node.items()}
    if isinstance(node, list):
        return [_shorten_strings(v, max_len) for v in node]
    return node


def truncate_envelope(env: dict[str, Any], limit: int) -> dict[str, Any]:
    """Make the serialized envelope fit in `limit` bytes.

    Step 1: repeatedly take the list in `data` with the largest serialized size and keep the
            longest prefix that fits (binary search). `total_available` keeps the original count
            of the first (top-level) list truncated unless the tool already set it.
    Step 2: if it still does not fit, shorten long strings.
    Step 3: as a last resort, drop `data` and say so. The provenance block is never dropped.
    """
    if serialized_size(env) <= limit:
        return env
    env = json.loads(json.dumps(env))  # deep copy; the caller's object is left untouched
    notices: list[str] = list(env.get("notices") or [])
    env["truncated"] = True

    data = env.get("data")
    if isinstance(data, dict):
        for _ in range(8):
            if serialized_size(env) <= limit:
                break
            lists = [(p, lst) for p, lst in _find_lists(data) if len(lst) > 0]
            if not lists:
                break
            path, records = max(lists, key=lambda item: serialized_size(item[1]))
            if env.get("total_available") is None and len(path) == 1:
                env["total_available"] = len(records)
            lo, hi = 0, len(records)
            while lo < hi:
                mid = (lo + hi + 1) // 2
                _set_path(data, path, records[:mid])
                if serialized_size(env) <= limit:
                    lo = mid
                else:
                    hi = mid - 1
            _set_path(data, path, records[:lo])
            dropped = len(records) - lo
            if dropped:
                note = f"Truncated `{'.'.join(str(p) for p in path)}`: kept {lo} of {len(records)} records to stay under {limit} bytes."
                notices.append(note)
                anchors_note = "`provenance.exact_anchors` may name records that were cut from this response."
                if (env.get("provenance") or {}).get("exact_anchors") and anchors_note not in notices:
                    notices.append(anchors_note)
                env["notices"] = notices

        for max_len in (2000, 800, 300, 120):
            if serialized_size(env) <= limit:
                break
            env["data"] = data = _shorten_strings(data, max_len)
            if not any(n.startswith("Long text fields") for n in notices):
                notices.append("Long text fields were shortened to stay under the payload limit.")
                env["notices"] = notices

    if serialized_size(env) > limit:
        env["data"] = None
        env["notices"] = [f"Result exceeded the {limit}-byte payload limit and was withheld. Narrow the query."]
        if serialized_size(env) > limit:  # pathological provenance: keep the mandatory fields only
            env["provenance"]["exact_anchors"] = env["provenance"]["exact_anchors"][:5]
        error = env.get("error")
        if serialized_size(env) > limit and isinstance(error, dict):  # an oversized error text
            for key in ("message", "hint"):
                if isinstance(error.get(key), str):
                    error[key] = error[key][:500]
            error["details"] = (error.get("details") or [])[:5]
    return env


# --------------------------------------------------------------------------------------
# Session hash and audit log (REQ-FN-004)
# --------------------------------------------------------------------------------------


def session_identifier(context: Context | None) -> str:
    """A per-client identifier on every transport. It is hashed before storage, never stored raw."""
    if context is None:
        return "in-process"
    try:
        rc = context.request_context
    except ValueError:  # Context built outside a request, e.g. a direct mcp.call_tool() in a unit test
        return "in-process"
    meta = rc.meta or {}
    if sid := meta.get(SESSION_META_KEY):  # sent by the web playground; works on every transport
        return f"meta:{sid}"
    headers = context.headers
    if headers is None:  # stdio and in-memory
        return _STDIO_SESSION
    if sid := headers.get("mcp-session-id"):  # 2025-era stateful HTTP session
        return f"mcp:{sid}"
    # The 2026-07-28 HTTP leg has no session: fall back to proxy-supplied client address + user agent.
    request = getattr(rc, "request", None)
    client = request.client.host if request is not None and getattr(request, "client", None) else "?"
    ip = (headers.get("x-forwarded-for") or client).split(",")[0].strip()
    return f"anon:{ip}|{headers.get('user-agent', '')}"


def session_hash(identifier: str, salt: str) -> str:
    """Salted SHA-256, rotated daily: the same client gets a different hash every UTC day."""
    day = datetime.now(UTC).strftime("%Y-%m-%d")
    return hashlib.sha256(f"{salt or _PROCESS_SALT}|{day}|{identifier}".encode()).hexdigest()[:32]


class AuditLog:
    """Appends sanitized rows to runtime.db `audit_log` and prunes rows older than the retention period."""

    _PRUNE_EVERY_S = 3600.0

    def __init__(self, runtime_db: RuntimeDB | None, salt: str, retention_days: int = 90) -> None:
        self.db = runtime_db
        self.salt = salt
        self.retention_days = retention_days
        self._last_prune = 0.0

    def write(
        self,
        *,
        session: str,
        tool_name: str,
        latency_ms: float,
        cache_status: str | None,
        verification_status: str | None,
        status_code: int,
        error_code: str | None,
    ) -> None:
        if self.db is None:
            return
        try:
            self.db.execute(
                "INSERT INTO audit_log (timestamp_utc, session_hash, tool_name, latency_ms, cache_status,"
                " verification_status, status_code, error_code) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    utc_now(),
                    session_hash(session, self.salt),
                    tool_name[:80],
                    latency_ms,
                    cache_status,
                    verification_status,
                    status_code,
                    error_code,
                ),
            )
            self._maybe_prune()
        except Exception:  # auditing must never break a tool call
            logger.exception("audit_log write failed")

    def _maybe_prune(self) -> None:
        now = time.monotonic()
        if self._last_prune and now - self._last_prune < self._PRUNE_EVERY_S:
            return
        self._last_prune = now
        self.prune()

    def prune(self) -> None:
        if self.db is None:
            return
        cutoff = (datetime.now(UTC) - timedelta(days=self.retention_days)).strftime("%Y-%m-%dT%H:%M:%SZ")
        self.db.execute("DELETE FROM audit_log WHERE timestamp_utc < ?", (cutoff,))


# --------------------------------------------------------------------------------------
# The choke point
# --------------------------------------------------------------------------------------


class GovernedMCPServer(MCPServer):
    def __init__(self, *args: Any, audit: AuditLog, max_payload_bytes: int = 16 * 1024, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.audit = audit
        self.max_payload_bytes = max_payload_bytes
        self._allowed_args: dict[str, tuple[str, ...]] = {}

    def add_tool(self, fn, *, annotations: ToolAnnotations | None = None, **kwargs: Any) -> None:  # type: ignore[override]
        # `@mcp.tool()` calls this. Every tool is registered read-only, whatever the caller passed.
        super().add_tool(fn, annotations=READ_ONLY, **kwargs)
        self._allowed_args.clear()

    async def _allowed(self, name: str) -> tuple[str, ...] | None:
        if not self._allowed_args:
            for tool in await self.list_tools():
                self._allowed_args[tool.name] = tuple((tool.input_schema or {}).get("properties", {}))
        return self._allowed_args.get(name)

    async def call_tool(  # type: ignore[override]
        self, name: str, arguments: dict[str, Any], context: Context | None = None
    ) -> CallToolResult | InputRequiredResult:
        audit_name = name
        started = time.perf_counter()
        status_code = 200
        env: dict[str, Any]
        try:
            allowed = await self._allowed(name)
            unknown = sorted(set(arguments or {}) - set(allowed)) if allowed is not None else []
            if unknown:
                # The SDK silently drops unknown arguments; a strict gateway reports them (REQ-FN-002).
                raise GatewayError(
                    "VALIDATION_ERROR",
                    f"{len(unknown)} unknown argument(s) for {name}: {', '.join(unknown)}",
                    details=[{"field": u, "rule": "unknown_argument", "message": "Argument is not accepted"} for u in unknown],
                    hint="Allowed arguments: " + ", ".join(allowed or ()),
                )
            result = await super().call_tool(name, arguments, context)
            if isinstance(result, InputRequiredResult):
                return result
            if result.structured_content and "provenance" in result.structured_content:
                env = result.structured_content
            else:
                logger.error("Tool %r returned no envelope", name)
                status_code = 500
                env = error_envelope("BAD_TOOL_OUTPUT", f"{name} returned a result without a provenance envelope")
            if env.get("error") is not None and status_code == 200:
                status_code = 400
        except MCPError:
            raise  # protocol-level refusal, not a tool result
        except GatewayError as exc:
            status_code = exc.status_code
            env = error_envelope(
                exc.code, exc.message, details=exc.details, hint=exc.hint, provenance=exc.provenance, notices=exc.notices
            )
        except ToolError as exc:
            cause = exc.__cause__
            if isinstance(cause, GatewayError):  # the SDK wraps exceptions raised inside tools
                status_code = cause.status_code
                env = error_envelope(
                    cause.code, cause.message, details=cause.details, hint=cause.hint,
                    provenance=cause.provenance, notices=cause.notices,
                )
            elif isinstance(cause, ValidationError):
                status_code = 400
                details = [
                    {"field": ".".join(str(p) for p in e["loc"]), "rule": e["type"], "message": e["msg"]}
                    for e in cause.errors(include_url=False, include_input=False, include_context=False)
                ]
                allowed = await self._allowed(name) or ()
                env = error_envelope(
                    "VALIDATION_ERROR",
                    f"{len(details)} invalid argument(s) for {name}",
                    details=details,
                    hint="Fix the listed fields and call again. Allowed arguments: " + ", ".join(allowed),
                )
            elif isinstance(exc, UnexpectedToolError):
                # Overriding call_tool pre-empts the SDK's own crash logging, so log here.
                status_code = 500
                logger.error("Tool %r raised an unexpected exception", name, exc_info=cause or exc)
                env = error_envelope(
                    "INTERNAL_ERROR",
                    f"{name} failed unexpectedly. The failure was logged; no partial data is returned.",
                )
            elif str(exc).startswith("Unknown tool"):
                status_code = 404
                shown = name if len(name) <= 80 else name[:80] + "…"
                env = error_envelope("UNKNOWN_TOOL", f"Unknown tool: {shown}", hint="Call tools/list for the tool catalog.")
                audit_name = "<unknown tool>"  # never store caller-chosen text in the audit log
            else:
                status_code = 400
                env = error_envelope("TOOL_ERROR", str(exc).removeprefix(f"Error executing tool {name}: "))

        env = truncate_envelope(env, self.max_payload_bytes)
        is_error = env.get("error") is not None
        latency_ms = round((time.perf_counter() - started) * 1000, 2)
        prov = env.get("provenance") or {}
        self.audit.write(
            session=session_identifier(context),
            tool_name=audit_name,
            latency_ms=latency_ms,
            cache_status=prov.get("cache_status"),
            verification_status=prov.get("verification_status"),
            status_code=status_code,
            error_code=(env.get("error") or {}).get("code"),
        )
        text = json.dumps(env, ensure_ascii=False, separators=(",", ":"))
        return CallToolResult(
            content=[TextContent(text=text)],
            structured_content=env,
            is_error=is_error,
            _meta={LATENCY_META_KEY: latency_ms},
        )
