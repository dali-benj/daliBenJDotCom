"""Contract tests for the governance choke point (REQ-FN-001..004, SAD CR-01).

They use a private server with probe tools, so they do not depend on the three suites.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Literal

import pytest
from mcp import Client
from pydantic import Field

from mcp_server.governance import (
    AuditLog,
    Envelope,
    GatewayError,
    GovernedMCPServer,
    Provenance,
    envelope,
    serialized_size,
    session_hash,
    truncate_envelope,
)
from one_itu_common.db import RuntimeDB

pytestmark = pytest.mark.anyio

LIMIT = 16 * 1024


def _prov(**over) -> Provenance:
    base = dict(
        source_system="ITU_RR_2024",
        document_or_endpoint="Article 5",
        edition_or_fetched_utc="2024",
        exact_anchors=["RR 5.430A"],
        cache_status="LOCAL_CORPUS",
        verification_status="VERIFIED_EXACT",
    )
    base.update(over)
    return Provenance(**base)


@pytest.fixture
def runtime_db(tmp_path: Path) -> RuntimeDB:
    db = RuntimeDB(tmp_path / "runtime.db")
    yield db
    db.close()


@pytest.fixture
def server(runtime_db: RuntimeDB) -> GovernedMCPServer:
    srv = GovernedMCPServer(
        "probe", version="0", log_level="ERROR", subscriptions=False,
        audit=AuditLog(runtime_db, "salt", 90), max_payload_bytes=LIMIT,
    )

    @srv.tool(title="Echo")
    async def echo(
        text: Annotated[str, Field(min_length=2, max_length=50)],
        region: Literal["1", "2", "3", "All"] = "All",
        limit: Annotated[int, Field(ge=1, le=5000)] = 5,
    ) -> Envelope:
        """Return `limit` records."""
        records = [{"n": i, "text": text * 20, "region": region} for i in range(limit)]
        return envelope(data={"records": records, "query": text}, total_available=limit, provenance=_prov())

    @srv.tool()
    async def crash(x: int = 0) -> Envelope:
        """Raise an unexpected exception."""
        raise KeyError("secret internal detail /etc/passwd")

    @srv.tool()
    async def upstream_down(x: int = 0) -> Envelope:
        """Raise an expected, sanitized failure."""
        raise GatewayError(
            "UPSTREAM_UNAVAILABLE", "The ITU DataHub did not answer.", hint="Try again later.",
            status_code=502, provenance=_prov(source_system="ITU_DATAHUB_V2", cache_status="LIVE"),
        )

    @srv.tool()
    async def huge_text(x: int = 0) -> Envelope:
        """One very long string and no list."""
        return envelope(data={"text": "word " * 20000}, provenance=_prov())

    return srv


@pytest.fixture(params=["auto", "legacy"])
async def client(request, server):
    async with Client(server, mode=request.param) as c:
        yield c


async def test_every_tool_is_read_only_and_publishes_the_envelope_schema(client):
    tools = (await client.list_tools()).tools
    assert {t.name for t in tools} == {"echo", "crash", "upstream_down", "huge_text"}
    for tool in tools:
        ann = tool.annotations
        assert (ann.read_only_hint, ann.destructive_hint, ann.idempotent_hint) == (True, False, True)
        assert {"data", "truncated", "total_available", "provenance"} <= set(tool.output_schema["properties"])


async def test_success_result_is_an_envelope_in_both_content_forms(client):
    result = await client.call_tool("echo", {"text": "ab"})
    assert result.is_error is False
    env = Envelope.model_validate(result.structured_content)
    assert env.truncated is False and env.total_available == 5 and env.error is None
    assert env.provenance.source_system == "ITU_RR_2024"
    assert Envelope.model_validate_json(result.content[0].text) == env


async def test_validation_error_is_structured_and_actionable(client):
    result = await client.call_tool("echo", {"text": "a", "region": "9", "limit": 0})
    assert result.is_error is True
    env = Envelope.model_validate(result.structured_content)
    assert env.error.code == "VALIDATION_ERROR"
    assert {d["field"] for d in env.error.details} == {"text", "region", "limit"}
    assert "text" in env.error.hint and "region" in env.error.hint
    assert env.provenance.verification_status == "NOT_FOUND"


async def test_unknown_argument_is_rejected(client):
    result = await client.call_tool("echo", {"text": "ab", "url": "http://evil.example"})
    env = Envelope.model_validate(result.structured_content)
    assert result.is_error is True and env.error.code == "VALIDATION_ERROR"
    assert env.error.details[0] == {"field": "url", "rule": "unknown_argument", "message": "Argument is not accepted"}


async def test_unknown_tool_returns_an_envelope(client):
    result = await client.call_tool("nope", {})
    env = Envelope.model_validate(result.structured_content)
    assert result.is_error is True and env.error.code == "UNKNOWN_TOOL"


async def test_crash_is_sanitized(client):
    result = await client.call_tool("crash", {})
    env = Envelope.model_validate(result.structured_content)
    assert result.is_error is True and env.error.code == "INTERNAL_ERROR"
    assert "secret" not in result.content[0].text and "passwd" not in result.content[0].text
    assert "Traceback" not in result.content[0].text


async def test_gateway_error_keeps_its_code_hint_and_source(client):
    result = await client.call_tool("upstream_down", {})
    env = Envelope.model_validate(result.structured_content)
    assert result.is_error is True
    assert env.error.code == "UPSTREAM_UNAVAILABLE" and env.error.hint == "Try again later."
    assert env.provenance.source_system == "ITU_DATAHUB_V2"
    assert env.provenance.verification_status == "NOT_FOUND"


async def test_oversized_list_is_truncated_under_the_limit(client):
    result = await client.call_tool("echo", {"text": "abcdefghij", "limit": 3000})
    env = Envelope.model_validate(result.structured_content)
    assert env.truncated is True and env.total_available == 3000
    assert 0 < len(env.data["records"]) < 3000
    assert len(result.content[0].text.encode()) <= LIMIT
    assert serialized_size(result.structured_content) <= LIMIT
    assert any("Truncated" in n for n in env.notices)


async def test_oversized_text_without_a_list_is_shortened(client):
    result = await client.call_tool("huge_text", {})
    env = Envelope.model_validate(result.structured_content)
    assert env.truncated is True and serialized_size(result.structured_content) <= LIMIT
    assert env.provenance.exact_anchors == ["RR 5.430A"]


async def test_audit_row_is_written_without_personal_data(client, runtime_db):
    await client.call_tool("echo", {"text": "ab"})
    await client.call_tool("upstream_down", {})
    rows = runtime_db.query("SELECT * FROM audit_log ORDER BY id")
    assert [r["tool_name"] for r in rows] == ["echo", "upstream_down"]
    ok, failed = rows
    assert ok["status_code"] == 200 and ok["error_code"] is None and ok["cache_status"] == "LOCAL_CORPUS"
    assert failed["status_code"] == 502 and failed["error_code"] == "UPSTREAM_UNAVAILABLE"
    assert ok["latency_ms"] >= 0 and len(ok["session_hash"]) == 32
    assert set(ok.keys()) == {
        "id", "timestamp_utc", "session_hash", "tool_name", "latency_ms",
        "cache_status", "verification_status", "status_code", "error_code",
    }


async def test_direct_call_passes_through_governance(server, runtime_db):
    result = await server.call_tool("echo", {"text": "ab", "limit": 2})
    assert result.structured_content["total_available"] == 2
    assert runtime_db.query_one("SELECT count(*) FROM audit_log")[0] == 1


def test_session_hash_is_salted_and_not_reversible_by_inspection():
    a = session_hash("anon:203.0.113.7|curl", "salt-1")
    b = session_hash("anon:203.0.113.7|curl", "salt-2")
    assert a != b and "203.0.113.7" not in a and len(a) == 32


def test_audit_prune_removes_rows_past_retention(runtime_db):
    audit = AuditLog(runtime_db, "salt", retention_days=90)
    runtime_db.execute(
        "INSERT INTO audit_log (timestamp_utc, session_hash, tool_name, latency_ms, status_code)"
        " VALUES ('2020-01-01T00:00:00Z', 'x', 'old', 1, 200)"
    )
    audit.write(session="s", tool_name="new", latency_ms=1.0, cache_status=None,
                verification_status=None, status_code=200, error_code=None)
    assert [r["tool_name"] for r in runtime_db.query("SELECT tool_name FROM audit_log")] == ["new"]


def test_runtime_db_uses_wal_and_busy_timeout(runtime_db):
    assert runtime_db.pragma("journal_mode") == "wal"
    assert int(runtime_db.pragma("busy_timeout")) >= 5000


def test_truncate_keeps_small_envelopes_untouched():
    env = envelope(data={"records": [1, 2, 3]}, provenance=_prov()).model_dump(mode="json")
    assert truncate_envelope(env, LIMIT) is env


# ---- hardening added after the security audit -------------------------------------------------


async def test_unknown_tool_with_a_huge_name_stays_small_and_is_not_stored(client, runtime_db):
    result = await client.call_tool("x" * 100_000, {})
    env = result.structured_content
    assert env["error"]["code"] == "UNKNOWN_TOOL"
    assert len(json.dumps(env)) < 16 * 1024
    rows = runtime_db.query("SELECT tool_name FROM audit_log WHERE error_code = 'UNKNOWN_TOOL'")
    assert rows and all(row["tool_name"] == "<unknown tool>" for row in rows)


def test_rate_limit_key_is_the_last_forwarded_hop_and_is_validated():
    from one_itu_common.http_middleware import client_ip, normalise_ip

    def scope(xff: str | None, peer: str = "172.18.0.5"):
        headers = [(b"x-forwarded-for", xff.encode())] if xff is not None else []
        return {"headers": headers, "client": (peer, 40000)}

    assert client_ip(scope("203.0.113.9")) == ("203.0.113.9", True)
    assert client_ip(scope("9.9.9.9, 203.0.113.9")) == ("203.0.113.9", True)  # the spoofed first entry is ignored
    assert client_ip(scope("not-an-ip")) == ("172.18.0.5", True)  # falls back to the peer, still limited
    assert client_ip(scope(None)) == ("172.18.0.5", False)
    assert normalise_ip("2001:db8:1:2:aaaa:bbbb:cccc:dddd") == normalise_ip("2001:db8:1:2::1") == "2001:db8:1:2::/64"
    assert normalise_ip("::ffff:203.0.113.9") == "203.0.113.9"
    assert normalise_ip("203.0.113.9:51234") == "203.0.113.9"


def test_a_day_long_window_frees_a_slot_when_the_oldest_event_is_a_day_old():
    from one_itu_common.http_middleware import SlidingWindowLimiter

    limiter = SlidingWindowLimiter(limit=2, window_s=86_400.0)
    assert limiter.check("a", now=0.0) == (True, 0)
    assert limiter.check("a", now=3_600.0) == (True, 0)
    allowed, retry_after = limiter.check("a", now=7_200.0)
    assert not allowed and retry_after == 79_201  # until the first event is 24 hours old
    assert limiter.check("b", now=7_200.0) == (True, 0)  # another address has its own count
    assert limiter.check("a", now=86_401.0) == (True, 0)
    assert limiter.check("a", now=86_402.0)[0] is False  # the second event is still inside the day
