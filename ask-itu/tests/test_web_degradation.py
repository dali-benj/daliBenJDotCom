"""Status notices of the web playground (REQ-UI-006): they name the degraded source in plain words."""

from __future__ import annotations

from typing import Any

import pytest

from web_app.tool_session import ToolRecord, degradation_of

TOOL = "search_itu_liaison_statements"


def _record(envelope: dict[str, Any], tool: str = TOOL) -> ToolRecord:
    return ToolRecord("c1", tool, "A", {}, envelope, envelope.get("error") is not None, 1.0, "llm")


def _provenance(system: str, cache_status: str = "MISS") -> dict[str, Any]:
    return {"source_system": system, "cache_status": cache_status, "edition_or_fetched_utc": "2026-12-29T10:15:00Z"}


def test_expired_copy_names_the_source_and_the_time_it_was_saved() -> None:
    notice = degradation_of(_record({"provenance": _provenance("IETF_DATATRACKER_V1", "STALE_FALLBACK"), "data": {}}))
    assert notice is not None
    assert (notice.level, notice.source, notice.code) == ("warning", "IETF_DATATRACKER_V1", "STALE_FALLBACK")
    assert notice.message == (
        "The IETF Datatracker API did not answer. The answer uses a copy saved on 2026-12-29 at 10:15 UTC, "
        "which may be out of date."
    )


def test_source_without_a_saved_copy_says_part_of_the_answer_may_be_missing() -> None:
    envelope = {"provenance": _provenance("ITU_DATAHUB_V2"), "error": {"code": "UPSTREAM_TIMEOUT", "message": "x"}}
    notice = degradation_of(_record(envelope, "get_ict_indicator"))
    assert notice is not None
    assert (notice.level, notice.source, notice.code) == ("warning", "ITU_DATAHUB_V2", "UPSTREAM_TIMEOUT")
    assert notice.message.startswith("The ITU DataHub API did not answer and no saved copy exists")
    assert "part of the answer may be missing" in notice.message


@pytest.mark.parametrize("code", ["CORPUS_UNAVAILABLE", "INTERNAL_ERROR", "MCP_TIMEOUT", "MCP_PROTOCOL_ERROR", "BAD_TOOL_OUTPUT"])
def test_gateway_failure_is_a_warning_about_the_gateway(code: str) -> None:
    notice = degradation_of(_record({"error": {"code": code, "message": "x"}}))
    assert notice is not None
    assert (notice.level, notice.source, notice.code) == ("warning", "MCP", code)


def test_unreachable_data_service_is_an_error() -> None:
    notice = degradation_of(_record({"error": {"code": "MCP_UNAVAILABLE", "message": "x"}}))
    assert notice is not None
    assert (notice.level, notice.source) == ("error", "MCP")


@pytest.mark.parametrize(
    "envelope",
    [
        {"provenance": _provenance("IETF_DATATRACKER_V1", "STALE_FALLBACK"), "data": {}},
        {"provenance": _provenance("ITU_DATAHUB_V2"), "error": {"code": "UPSTREAM_UNAVAILABLE", "message": "x"}},
        {"error": {"code": "INTERNAL_ERROR", "message": "x"}},
        {"error": {"code": "MCP_UNAVAILABLE", "message": "x"}},
    ],
)
def test_notices_do_not_use_internal_names(envelope: dict[str, Any]) -> None:
    """The notice is read by a visitor: no tool name, and no 'MCP', 'suite' or 'tool' in the sentence."""
    notice = degradation_of(_record(envelope))
    assert notice is not None
    lowered = notice.message.lower()
    assert TOOL not in notice.message
    assert all(word not in lowered for word in ("mcp", "suite", "tool"))


def test_healthy_result_has_no_notice() -> None:
    assert degradation_of(_record({"provenance": _provenance("ITU_RR_2024", "LOCAL_CORPUS"), "data": {}})) is None
