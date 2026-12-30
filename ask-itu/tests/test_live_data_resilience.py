"""Suite A cache, degradation and source selection through the MCP layer. No network.

REQ-FN-106 (TTL cache, STALE_FALLBACK, sanitized UPSTREAM_UNAVAILABLE), REQ-QA-001 (an outage
fails only the call that needed the source), REQ-QA-006 (no raw upstream text, outbound
allowlist), ADR-007 (ITU DataHub first, verified mirror as fallback).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

from mcp_server.upstream.http import DATA360_HOST, DATAHUB_HOST, DATATRACKER_HOST
from test_upstream_fakes import FakeUpstream, gateway

pytestmark = pytest.mark.anyio

SRC = Path(__file__).resolve().parents[1] / "src"

# One call per tool: (tool, arguments, host it depends on in `data360` mode).
CALLS: list[tuple[str, dict[str, Any], str]] = [
    ("search_ict_indicators", {"query": "internet users"}, DATA360_HOST),
    ("get_country_indicator_series", {"country": "Kenya", "indicator_code": "IT_NET_USER"}, DATA360_HOST),
    ("compare_countries_connectivity", {"countries": ["Kenya", "Morocco"], "indicator_codes": ["MOB_COV_5G"]}, DATA360_HOST),
    ("get_indicator_methodology", {"indicator_code": "MOB_COV_4G"}, DATA360_HOST),
    ("search_itu_liaison_statements", {"study_group": "SG13"}, DATATRACKER_HOST),
]
TOOLS = [call[0] for call in CALLS]
SOURCE = {DATA360_HOST: "WB_DATA360_ITU_DH", DATATRACKER_HOST: "IETF_DATATRACKER_V1"}
RAW_UPSTREAM_TEXT = ("secret", "Traceback", "TypeError", "/srv/app", "handler.js", "<html", "maintenance")
SERIES = ("get_country_indicator_series", {"country": "Kenya", "indicator_code": "IT_NET_USER", "start_year": 2024})


def audit_rows(gw) -> list[dict[str, Any]]:
    rows = gw.runtime.runtime_db.query(
        "SELECT tool_name, cache_status, verification_status, status_code, error_code FROM audit_log ORDER BY id"
    )
    return [dict(row) for row in rows]


# --------------------------------------------------------------------------------------
# Cache (REQ-FN-106)
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(("tool", "arguments", "_host"), CALLS, ids=TOOLS)
async def test_second_identical_call_is_a_cache_hit_with_no_upstream_request(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tool: str, arguments: dict, _host: str):
    async with gateway(tmp_path, monkeypatch, mode="data360") as gw:
        first = await gw.call(tool, **arguments)
        requests = len(gw.upstream.calls)
        second = await gw.call(tool, **arguments)
        assert len(gw.upstream.calls) == requests > 0
    assert (first.provenance.cache_status, second.provenance.cache_status) == ("LIVE", "CACHE_HIT")
    assert second.data == first.data
    assert second.provenance.edition_or_fetched_utc == first.provenance.edition_or_fetched_utc
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", first.provenance.edition_or_fetched_utc)


@pytest.mark.parametrize(("tool", "arguments", "_host"), CALLS, ids=TOOLS)
async def test_expired_entry_is_fetched_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tool: str, arguments: dict, _host: str):
    async with gateway(tmp_path, monkeypatch, mode="data360") as gw:
        await gw.call(tool, **arguments)
        requests = len(gw.upstream.calls)
        gw.expire_cache()
        again = await gw.call(tool, **arguments)
        assert len(gw.upstream.calls) == 2 * requests
    assert again.provenance.cache_status == "LIVE"


async def test_cache_entries_use_the_three_configured_ttls(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    async with gateway(tmp_path, monkeypatch, mode="data360") as gw:
        for tool, arguments, _ in CALLS:
            await gw.call(tool, **arguments)
        rows = gw.runtime.runtime_db.query(
            "SELECT source_system, CAST(strftime('%s', expires_at_utc) AS INTEGER) - CAST(strftime('%s', fetched_at_utc) AS INTEGER) AS ttl"
            " FROM api_cache"
        )
        settings = gw.runtime.settings
    ttls = {(row["source_system"], row["ttl"]) for row in rows}
    assert ttls == {
        ("WB_DATA360_ITU_DH", settings.ttl_catalog_s),   # catalog and methodology
        ("WB_DATA360_ITU_DH", settings.ttl_series_s),    # observations
        ("IETF_DATATRACKER_V1", settings.ttl_catalog_s),  # group catalogue
        ("IETF_DATATRACKER_V1", settings.ttl_liaison_s),  # search results
    }
    assert (settings.ttl_series_s, settings.ttl_catalog_s, settings.ttl_liaison_s) == (6 * 3600, 24 * 3600, 3600)


async def test_a_shared_catalog_is_fetched_once_for_different_tools(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    async with gateway(tmp_path, monkeypatch, mode="data360") as gw:
        for tool, arguments, host in CALLS:
            if host == DATA360_HOST:
                await gw.call(tool, **arguments)
        catalog_requests = [
            c for c in gw.upstream.calls if c.path == "/data360/metadata" and "database_id eq 'ITU_DH' and type" in c.body["query"]
        ]
    assert len(catalog_requests) == 1


# --------------------------------------------------------------------------------------
# Stale fallback and sanitized failure (REQ-FN-106)
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("failure", ["http_500", "http_503", "timeout", "connect", "plain_text", "html", "forbidden"])
@pytest.mark.parametrize(("tool", "arguments", "host"), CALLS, ids=TOOLS)
async def test_upstream_failure_with_an_expired_entry_serves_it_as_stale(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tool: str, arguments: dict, host: str, failure: str):
    async with gateway(tmp_path, monkeypatch, mode="data360") as gw:
        fresh = await gw.call(tool, **arguments)
        gw.expire_cache()
        gw.upstream.fail[host] = failure
        stale = await gw.call(tool, **arguments)
        audit = audit_rows(gw)[-1]
    fetched = fresh.provenance.edition_or_fetched_utc
    assert stale.error is None and stale.data == fresh.data
    assert stale.provenance.cache_status == "STALE_FALLBACK"
    assert stale.provenance.edition_or_fetched_utc == fetched
    assert stale.provenance.source_system == SOURCE[host]
    stale_notices = [notice for notice in stale.notices if "STALE_FALLBACK" in notice]
    assert stale_notices and all(f"fetched at {fetched}" in notice for notice in stale_notices)
    assert not any(marker in json.dumps(stale.model_dump(mode="json")) for marker in RAW_UPSTREAM_TEXT)
    assert (audit["cache_status"], audit["status_code"], audit["error_code"]) == ("STALE_FALLBACK", 200, None)


@pytest.mark.parametrize("failure", ["http_500", "timeout", "connect", "plain_text", "html", "forbidden"])
@pytest.mark.parametrize(("tool", "arguments", "host"), CALLS, ids=TOOLS)
async def test_upstream_failure_with_an_empty_cache_is_a_sanitized_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tool: str, arguments: dict, host: str, failure: str):
    upstream = FakeUpstream(fail={host: failure})
    async with gateway(tmp_path, monkeypatch, mode="data360", upstream=upstream) as gw:
        env = await gw.call(tool, **arguments)
        audit = audit_rows(gw)[-1]
        assert gw.cache_rows() == 0  # a failed answer is never stored
    assert env.data is None and env.error.code == "UPSTREAM_UNAVAILABLE"
    assert "unavailable" in env.error.message and "no stored answer" in env.error.message
    assert env.error.hint.startswith("Try again later.")
    prov = env.provenance
    assert (prov.source_system, prov.cache_status, prov.verification_status) == (SOURCE[host], "LIVE", "NOT_FOUND")
    assert prov.document_or_endpoint == host
    assert not any(marker in json.dumps(env.model_dump(mode="json")) for marker in RAW_UPSTREAM_TEXT)
    assert (audit["tool_name"], audit["status_code"], audit["error_code"]) == (tool, 502, "UPSTREAM_UNAVAILABLE")


async def test_stale_notice_names_the_failure_in_fixed_words(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    async with gateway(tmp_path, monkeypatch, mode="data360") as gw:
        fresh = await gw.call(*SERIES[:1], **SERIES[1])
        gw.expire_cache()
        gw.upstream.fail[DATA360_HOST] = "http_500"
        stale = await gw.call(*SERIES[:1], **SERIES[1])
        retried = [c for c in gw.upstream.calls if c.path == "/data360/data"]
    assert stale.notices[0] == (
        "World Bank Data360 (ITU DataHub dataset) could not be reached (the server failed (HTTP 500)). This is the last "
        f"answer stored by the gateway, fetched at {fresh.provenance.edition_or_fetched_utc} (STALE_FALLBACK)."
    )
    assert len(retried) == 3  # the first call, then one attempt and one retry


async def test_recovery_after_an_outage_returns_live_data_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    async with gateway(tmp_path, monkeypatch, mode="data360") as gw:
        await gw.call(*SERIES[:1], **SERIES[1])
        gw.expire_cache()
        gw.upstream.fail[DATA360_HOST] = "timeout"
        stale = await gw.call(*SERIES[:1], **SERIES[1])
        gw.upstream.fail.clear()
        live = await gw.call(*SERIES[:1], **SERIES[1])
    assert (stale.provenance.cache_status, live.provenance.cache_status) == ("STALE_FALLBACK", "LIVE")
    assert not any("STALE_FALLBACK" in notice for notice in live.notices)


# --------------------------------------------------------------------------------------
# Source selection (ADR-007) and outbound allowlist (REQ-QA-006)
# --------------------------------------------------------------------------------------


async def test_auto_mode_falls_back_from_the_recorded_403_to_the_mirror_and_says_so(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    async with gateway(tmp_path, monkeypatch, mode="auto") as gw:  # the ITU DataHub answers the recorded 403
        env = await gw.call(*SERIES[:1], **SERIES[1])
        assert len(gw.upstream.calls_to(DATAHUB_HOST)) == 1  # a refusal is not retried
    assert env.error is None and env.data["series"][0]["value"] == 34.976225
    assert env.provenance.source_system == "WB_DATA360_ITU_DH"
    assert env.notices[0] == (
        "The ITU DataHub API (api.datahub.itu.int) could not be used: access was refused (HTTP 403). "
        "The World Bank Data360 mirror of the same ITU dataset was used instead."
    )
    assert "This is a mirror, not the ITU API itself." in env.notices[1]


@pytest.mark.parametrize("failure", ["http_500", "timeout", "plain_text", "html", "connect"])
async def test_auto_mode_falls_back_on_every_kind_of_datahub_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str):
    upstream = FakeUpstream(datahub="contract", fail={DATAHUB_HOST: failure})
    async with gateway(tmp_path, monkeypatch, mode="auto", upstream=upstream) as gw:
        env = await gw.call(*SERIES[:1], **SERIES[1])
    assert env.error is None and env.provenance.source_system == "WB_DATA360_ITU_DH"
    assert env.notices[0].startswith("The ITU DataHub API (api.datahub.itu.int) could not be used: ")
    assert not any(marker in json.dumps(env.model_dump(mode="json")) for marker in RAW_UPSTREAM_TEXT)


async def test_auto_mode_does_not_repeat_a_refused_request_for_15_minutes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    async with gateway(tmp_path, monkeypatch, mode="auto") as gw:
        await gw.call(*SERIES[:1], **SERIES[1])
        later = await gw.call("get_indicator_methodology", indicator_code="MOB_COV_4G")
        cached = await gw.call(*SERIES[:1], **SERIES[1])
        assert len(gw.upstream.calls_to(DATAHUB_HOST)) == 1
    assert "It is tried again 15 minutes after that failure." in later.notices[0]
    assert cached.provenance.cache_status == "CACHE_HIT" and "could not be used at" in cached.notices[0]


async def test_auto_mode_uses_the_itu_datahub_when_it_answers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Contract unverified from the build machine: the DataHub payloads follow a third party's description."""
    async with gateway(tmp_path, monkeypatch, mode="auto", upstream=FakeUpstream(datahub="contract")) as gw:
        env = await gw.call(*SERIES[:1], **SERIES[1])
        assert gw.upstream.calls_to(DATA360_HOST) == []
    assert env.provenance.source_system == "ITU_DATAHUB_V2" and env.data["indicator"]["code"] == "11624"
    assert not any("mirror" in notice for notice in env.notices)


async def test_auto_mode_with_both_sources_down_reports_the_mirror_and_both_reasons(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    upstream = FakeUpstream(fail={DATA360_HOST: "http_503"})
    async with gateway(tmp_path, monkeypatch, mode="auto", upstream=upstream) as gw:
        env = await gw.call(*SERIES[:1], **SERIES[1])
    assert env.error.code == "UPSTREAM_UNAVAILABLE" and "HTTP 503" in env.error.message
    assert env.provenance.source_system == "WB_DATA360_ITU_DH"
    assert "access was refused (HTTP 403)" in env.notices[0]


async def test_auto_mode_serves_a_stale_mirror_answer_when_both_sources_are_down(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    async with gateway(tmp_path, monkeypatch, mode="auto") as gw:
        fresh = await gw.call(*SERIES[:1], **SERIES[1])
        gw.expire_cache()
        gw.upstream.fail[DATA360_HOST] = "timeout"
        stale = await gw.call(*SERIES[:1], **SERIES[1])
    assert stale.data == fresh.data and stale.provenance.cache_status == "STALE_FALLBACK"
    assert stale.provenance.source_system == "WB_DATA360_ITU_DH"


async def test_strict_datahub_mode_never_contacts_the_world_bank_host(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    async with gateway(tmp_path, monkeypatch, mode="datahub") as gw:  # the ITU DataHub answers the recorded 403
        envs = [await gw.call(tool, **arguments) for tool, arguments, host in CALLS if host == DATA360_HOST]
        assert gw.upstream.calls_to(DATA360_HOST) == []
        assert len(gw.upstream.calls_to(DATAHUB_HOST)) == 4
        assert DATA360_HOST not in gw.runtime.cache["live_data.http_client"].allowed
    for env in envs:
        assert env.error.code == "UPSTREAM_UNAVAILABLE"
        assert env.error.message == (
            "ITU DataHub API v2 is unavailable: access was refused (HTTP 403). The gateway holds no stored answer for this request."
        )
        assert (env.provenance.source_system, env.provenance.cache_status) == ("ITU_DATAHUB_V2", "LIVE")
        assert env.notices == []


async def test_data360_mode_never_contacts_the_itu_datahub(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    async with gateway(tmp_path, monkeypatch, mode="data360") as gw:
        for tool, arguments, _ in CALLS:
            assert (await gw.call(tool, **arguments)).error is None
        assert gw.upstream.calls_to(DATAHUB_HOST) == []
        assert {call.host for call in gw.upstream.calls} == {DATA360_HOST, DATATRACKER_HOST}


async def test_every_request_goes_to_an_allowlisted_https_host_built_from_constants(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    async with gateway(tmp_path, monkeypatch, mode="auto") as gw:
        await gw.call("get_country_indicator_series", country="https://evil.example/x", indicator_code="IT_NET_USER")
        await gw.call("search_ict_indicators", query="https://evil.example/collect?x=1")
        await gw.call("search_itu_liaison_statements", query="https://evil.example/ imt", study_group="https://evil.example")
        hosts = {call.host for call in gw.upstream.calls}
    assert hosts <= {DATAHUB_HOST, DATA360_HOST, DATATRACKER_HOST}


async def test_invalid_source_setting_fails_the_indicator_tools_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    async with gateway(tmp_path, monkeypatch, mode="worldbank") as gw:
        env = await gw.call(*SERIES[:1], **SERIES[1])
        liaisons = await gw.call("search_itu_liaison_statements", study_group="SG13")
        assert {call.host for call in gw.upstream.calls} == {DATATRACKER_HOST}
        audit = audit_rows(gw)
    assert env.error.code == "CONFIGURATION_ERROR"
    assert env.error.hint == "The operator must set ONE_ITU_ICT_SOURCE to one of: auto, datahub, data360."
    assert liaisons.error is None and len(liaisons.data["statements"]) == 4
    assert [(row["status_code"], row["error_code"]) for row in audit] == [(500, "CONFIGURATION_ERROR"), (200, None)]


# --------------------------------------------------------------------------------------
# Isolation (REQ-QA-001)
# --------------------------------------------------------------------------------------


async def test_an_outage_fails_only_the_calls_that_need_the_source(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    upstream = FakeUpstream(fail={DATATRACKER_HOST: "http_500"})
    async with gateway(tmp_path, monkeypatch, mode="data360", upstream=upstream) as gw:
        liaisons = await gw.call("search_itu_liaison_statements")
        series = await gw.call(*SERIES[:1], **SERIES[1])
        tools = await gw.client.list_tools()
        upstream.fail = {DATA360_HOST: "timeout"}
        methodology = await gw.call("get_indicator_methodology", indicator_code="MOB_COV_5G")
        liaisons_again = await gw.call("search_itu_liaison_statements")
    assert liaisons.error.code == "UPSTREAM_UNAVAILABLE" and liaisons.provenance.source_system == "IETF_DATATRACKER_V1"
    assert series.error is None
    assert {tool.name for tool in tools.tools} == set(TOOLS)
    assert methodology.error.code == "UPSTREAM_UNAVAILABLE" and liaisons_again.error is None


async def test_registering_the_suite_and_listing_tools_builds_no_client_and_sends_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    async with gateway(tmp_path, monkeypatch) as gw:
        tools = await gw.client.list_tools()
        assert "live_data.services" not in gw.runtime.cache
        assert gw.upstream.calls == []
    assert [tool.name for tool in tools.tools] == TOOLS


def test_only_suite_a_imports_the_upstream_package():
    """Suites B and C, the server and the web app must not depend on the live-data code."""
    importing = re.compile(r"^\s*(from|import)\s+(\.+|mcp_server\.)upstream\b", re.MULTILINE)
    offenders = [
        str(path.relative_to(SRC))
        for path in SRC.rglob("*.py")
        if "upstream" not in path.parts and path.name != "live_data.py" and importing.search(path.read_text(encoding="utf-8"))
    ]
    assert offenders == []
