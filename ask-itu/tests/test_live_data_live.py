"""Suite A against the real public APIs. Network required; run with `uv run pytest -m live`.

These tests are skipped unless the `live` marker is selected on the command line. They send a
handful of read-only requests with the gateway's own HTTP client (real transport, allowlist on).
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import pytest
from mcp import Client

from mcp_server.governance import AuditLog, GovernedMCPServer
from mcp_server.runtime import Runtime, set_runtime
from mcp_server.suites import live_data
from mcp_server.upstream.services import ICT_SOURCE_ENV
from test_upstream_fakes import Gateway, settings_for

pytestmark = [pytest.mark.anyio, pytest.mark.live]


@pytest.fixture(autouse=True)
def _only_when_selected(request: pytest.FixtureRequest) -> None:
    expression = request.config.getoption("markexpr") or ""
    if "live" not in expression or "not live" in expression:
        pytest.skip("live test: run with -m live")


@asynccontextmanager
async def live_gateway(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str) -> AsyncIterator[Gateway]:
    """Suite A on a private server with a temporary runtime.db and the real HTTP transport."""
    monkeypatch.setenv(ICT_SOURCE_ENV, mode)
    settings = settings_for(tmp_path)
    runtime = Runtime(settings)
    set_runtime(runtime)
    server = GovernedMCPServer(
        "suite-a-live", version="0", log_level="ERROR", subscriptions=False,
        audit=AuditLog(runtime.runtime_db, "test-salt", 90), max_payload_bytes=settings.max_payload_bytes,
    )
    live_data.register(server)
    try:
        async with Client(server) as client:
            yield Gateway(client, None, runtime)
    finally:
        await runtime.aclose()
        set_runtime(None)


async def test_live_data360_series_for_kenya(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    async with live_gateway(tmp_path, monkeypatch, "data360") as gw:
        env = await gw.call("get_country_indicator_series", country="Kenya", indicator_code="IT_NET_USER", start_year=2015)
        again = await gw.call("get_country_indicator_series", country="Kenya", indicator_code="IT_NET_USER", start_year=2015)
    assert env.error is None, env.error
    assert (env.provenance.source_system, env.provenance.cache_status) == ("WB_DATA360_ITU_DH", "LIVE")
    assert env.data["country"]["iso3"] == "KEN" and env.data["indicator"]["code"] == "IT_NET_USER"
    series = env.data["series"]
    assert len(series) >= 5 and [p["year"] for p in series] == sorted({p["year"] for p in series})
    assert all(0 <= p["value"] <= 100 and p["anchor"] == f"IT_NET_USER:KEN:{p['year']}" for p in series)
    assert any("World Bank Data360" in notice for notice in env.notices)
    assert again.provenance.cache_status == "CACHE_HIT" and again.data == env.data


async def test_live_datatracker_statements_of_sg13(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    async with live_gateway(tmp_path, monkeypatch, "data360") as gw:
        env = await gw.call("search_itu_liaison_statements", study_group="SG13", limit=5)
    assert env.error is None, env.error
    assert (env.provenance.source_system, env.provenance.cache_status) == ("IETF_DATATRACKER_V1", "LIVE")
    statements = env.data["statements"]
    assert len(statements) == 5 and len({s["id"] for s in statements}) == 5
    dates = [s["posted_date"] for s in statements]
    assert all(dates) and dates == sorted(dates, reverse=True)
    assert all(s["source_url"] == f"https://datatracker.ietf.org/liaison/{s['id']}/" and s["state"] == "posted" for s in statements)
    assert all(any("SG13" in name.replace(" ", "") or "SG 13" in name for name in s["from"] + s["to"]) for s in statements)
    assert "@" not in json.dumps(env.model_dump(mode="json"))


async def test_live_auto_mode_answers_from_the_itu_datahub_or_from_the_mirror(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """From a host the ITU DataHub blocks (HTTP 403) the mirror answers and a notice says so."""
    async with live_gateway(tmp_path, monkeypatch, "auto") as gw:
        env = await gw.call("search_ict_indicators", query="internet users", limit=3)
    assert env.error is None, env.error
    assert env.data["indicators"]
    if env.provenance.source_system == "WB_DATA360_ITU_DH":
        assert env.notices[0].startswith("The ITU DataHub API (api.datahub.itu.int) could not be used: ")
        assert env.data["indicators"][0]["indicator_code"] == "IT_NET_USER"
    else:
        assert env.provenance.source_system == "ITU_DATAHUB_V2"
