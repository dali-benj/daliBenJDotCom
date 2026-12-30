"""search_itu_liaison_statements through the MCP layer (REQ-FN-105, REQ-SW-002). No network.

Upstream answers come from recordings of the IETF Datatracker API (see tests/test_upstream_fakes.py).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mcp_server.governance import serialized_size
from mcp_server.upstream.http import DATA360_HOST, DATAHUB_HOST, DATATRACKER_HOST
from test_upstream_fakes import FakeUpstream, gateway

pytestmark = pytest.mark.anyio

TOOL = "search_itu_liaison_statements"


def ids(env) -> list[int]:
    return [statement["id"] for statement in env.data["statements"]]


async def test_default_call_lists_the_newest_posted_statements_once_each(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    async with gateway(tmp_path, monkeypatch) as gw:
        env = await gw.call(TOOL)
        assert {call.host for call in gw.upstream.calls} == {DATATRACKER_HOST}  # no ICT source is contacted
    assert ids(env) == [2296, 2294, 2207, 2204, 2160, 2147, 2019, 1981, 1711, 1703]
    assert env.total_available == 13 and env.truncated is False and env.error is None
    assert env.data["filters"] == {
        "title_words": [], "groups": "all ITU groups", "action_required": None, "since_date": None, "until_date": None,
    }
    prov = env.provenance
    assert (prov.source_system, prov.cache_status, prov.verification_status) == ("IETF_DATATRACKER_V1", "LIVE", "VERIFIED_EXACT")
    assert "https://datatracker.ietf.org/api/v1/liaisons/liaisonstatement/" in prov.document_or_endpoint
    assert prov.exact_anchors[0] == "IETF-LS-2296" and "https://datatracker.ietf.org/liaison/2296/" in prov.exact_anchors
    assert env.notices == []


async def test_statement_record_has_the_documented_fields(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    async with gateway(tmp_path, monkeypatch) as gw:
        env = await gw.call(TOOL, study_group="SG13", limit=3)
    assert ids(env) == [2294, 2207, 2204] and env.total_available == 4
    assert env.data["filters"]["groups"] == "ITU-T SG13 and its sub-groups"
    assert env.data["statements"][2] == {
        "anchor": "IETF-LS-2204",
        "id": 2204,
        "title": "LS on deterministic networking work of draft Recommendation ITU-T Y.qos-sre-rf in Q6/WP4 of ITU-T SG13",
        "from": ["ITU-T SG 13"],
        "to": ["Deterministic Networking"],
        "posted_date": "2026-07-21",
        "deadline": "2026-09-30",
        "purpose": "For action",
        "action_required": True,
        "tags": ["Action Taken"],
        "state": "posted",
        "source_url": "https://datatracker.ietf.org/liaison/2204/",
    }
    received = env.data["statements"][0]  # sent to SG13 by an IETF group: both directions are searched
    assert received["from"] == ["Benchmarking & Performance Measurements"] and "ITU-T SG 13" in received["to"]
    assert (received["purpose"], received["action_required"], received["deadline"]) == ("For information", False, None)


async def test_result_never_contains_contact_names_or_addresses(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    async with gateway(tmp_path, monkeypatch) as gw:
        env = await gw.call(TOOL, limit=25)
    text = json.dumps(env.model_dump(mode="json"))
    assert len(env.data["statements"]) == 13
    assert "@" not in text and "<redacted>" not in text and "contact" not in text.lower() and "list_email" not in text


@pytest.mark.parametrize(("study_group", "sent_ids"), [("SG2", "78,2073"), ("SG20", "2103"), ("SG21", "2571")])
async def test_study_group_number_is_matched_exactly_not_by_prefix(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, study_group: str, sent_ids: str):
    async with gateway(tmp_path, monkeypatch) as gw:
        env = await gw.call(TOOL, study_group=study_group)
        events = [c.params for c in gw.upstream.calls if c.path.endswith("/liaisonstatementevent/")]
    assert env.error is None
    assert [p.get("statement__from_groups__in") or p.get("statement__to_groups__in") for p in events] == [sent_ids, sent_ids]
    expected = ["'SG2' was read as ITU-T Study Group 2. Pass 'ITU-D SG2' for the ITU-D study group."] if study_group == "SG2" else []
    assert env.notices == expected


@pytest.mark.parametrize(
    ("action_required", "expected", "purposes"),
    [
        (True, [2204, 2160, 2019, 1981], {"For action"}),
        (False, [2296, 2294, 2207, 2147, 1711, 1703, 1702, 216, 53], {"For information"}),
    ],
)
async def test_action_required_filters_on_the_purpose(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, action_required: bool, expected: list[int], purposes: set[str]):
    async with gateway(tmp_path, monkeypatch) as gw:
        env = await gw.call(TOOL, action_required=action_required, limit=25)
    assert ids(env) == expected and env.total_available == len(expected)
    assert {s["purpose"] for s in env.data["statements"]} == purposes
    assert all(s["action_required"] is action_required for s in env.data["statements"])


async def test_action_required_does_not_claim_the_action_is_still_open(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    async with gateway(tmp_path, monkeypatch) as gw:
        env = await gw.call(TOOL, action_required=True)
    tags = {s["id"]: s["tags"] for s in env.data["statements"]}
    assert tags[2204] == ["Action Taken"] and tags[2160] == ["Action Required"]


async def test_query_words_must_all_occur_in_the_title(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    async with gateway(tmp_path, monkeypatch) as gw:
        env = await gw.call(TOOL, query="liaison statements on the IMT roadmap", action_required=True)
        sent = [c.params for c in gw.upstream.calls if c.path.endswith("/liaisonstatement/")]
    assert ids(env) == [2160, 2019, 1981] and env.total_available == 3
    assert env.data["filters"]["title_words"] == ["IMT", "roadmap"]
    assert all(p["title__iregex"] == "(?=.*IMT)(?=.*roadmap)" and p["purpose"] == "action" and p["state"] == "posted" for p in sent)
    assert all("roadmap" in s["title"] and "IMT" in s["title"] for s in env.data["statements"])


async def test_query_text_cannot_inject_a_regular_expression_or_a_filter(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    async with gateway(tmp_path, monkeypatch) as gw:
        env = await gw.call(TOOL, query="(.*)|^.*$ &state=draft IMT")
        sent = [c.params for c in gw.upstream.calls if c.path.endswith("/liaisonstatement/")]
    assert env.error is None
    assert all(p["state"] == "posted" and p["title__iregex"] == "(?=.*state)(?=.*draft)(?=.*IMT)" for p in sent)


async def test_query_without_a_searchable_word_is_ignored_with_a_notice(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    async with gateway(tmp_path, monkeypatch) as gw:
        env = await gw.call(TOOL, query="the liaison statements", limit=2)
    assert ids(env) == [2296, 2294]
    assert env.notices == ["query held no searchable word after common words were removed; it was ignored."]


async def test_date_range_is_inclusive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    async with gateway(tmp_path, monkeypatch) as gw:
        env = await gw.call(TOOL, since_date="2026-07-21", until_date="2026-07-24")
        one_day = await gw.call(TOOL, since_date="2026-07-21", until_date="2026-07-21")
    assert ids(env) == [2207, 2204] and [s["posted_date"] for s in env.data["statements"]] == ["2026-07-24", "2026-07-21"]
    assert ids(one_day) == [2204]


async def test_no_match_is_a_successful_empty_result_not_an_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Recorded on 2026-12-29: nothing to or from an ITU-R group was posted after 2020-12-08."""
    async with gateway(tmp_path, monkeypatch) as gw:
        env = await gw.call(TOOL, study_group="ITU-R", since_date="2023-01-01")
        older = await gw.call(TOOL, study_group="ITU-R")
    assert env.error is None and env.data["statements"] == [] and env.total_available == 0
    assert env.data["message"].startswith("No posted liaison statement matches these filters.")
    assert env.provenance.exact_anchors == []
    assert ids(older) == [1711, 1703, 1702, 216, 53]


@pytest.mark.parametrize(
    ("arguments", "fragment"),
    [
        ({"since_date": "2026-02-30"}, "YYYY-MM-DD"),
        ({"since_date": "2026/01/01"}, None),
        ({"until_date": "yesterday"}, None),
        ({"since_date": "2026-06-01", "until_date": "2026-01-01"}, "Swap"),
        ({"study_group": "SG99"}, "Valid choices: ITU-T, ITU-R, ITU-D, SG2, SG3"),
        ({"study_group": "banana"}, "Valid choices"),
        ({"limit": 0}, None),
        ({"limit": 26}, None),
        ({"action_required": "maybe"}, None),
        ({"query": "x" * 201}, None),
    ],
)
async def test_invalid_arguments_are_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, arguments: dict, fragment: str | None):
    async with gateway(tmp_path, monkeypatch) as gw:
        env = await gw.call(TOOL, **arguments)
        statement_calls = [c for c in gw.upstream.calls if "liaisons" in c.path]
    assert env.error.code == "VALIDATION_ERROR" and env.data is None
    assert statement_calls == []
    if fragment:
        assert fragment in (env.error.hint or "")


async def test_unknown_study_group_suggests_close_names(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    async with gateway(tmp_path, monkeypatch) as gw:
        env = await gw.call(TOOL, study_group="SG99")
    assert env.error.message == "study_group: 'SG99' is not an ITU group known to the IETF Datatracker. Did you mean: SG9?"
    assert env.error.details[0]["field"] == "study_group"


async def test_largest_result_stays_under_16_kb(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """25 statements: 30 copies of a recorded statement with a long title, each with its posted event."""
    upstream = FakeUpstream()
    fake = upstream.datatracker
    template = fake.statements[2207]
    event = next(e for e in fake.events if e["statement"].rstrip("/").endswith("/2207"))
    for n in range(30):
        new_id = 9000 + n
        fake.statements[new_id] = {**template, "id": new_id, "resource_uri": f"/api/v1/liaisons/liaisonstatement/{new_id}/"}
        fake.events.append({
            **event, "id": 90000 + n, "statement": f"/api/v1/liaisons/liaisonstatement/{new_id}/",
            "time": f"2026-12-{n + 1:02d}T10:00:00Z",
        })
    async with gateway(tmp_path, monkeypatch, upstream=upstream) as gw:
        env = await gw.call(TOOL, limit=25)
    assert env.error is None and env.total_available == 43
    assert serialized_size(env.model_dump(mode="json")) <= 16 * 1024
    assert ids(env)[:3] == [9029, 9028, 9027]
    if env.truncated:
        assert any(notice.startswith("Truncated `statements`") for notice in env.notices)
    else:
        assert len(env.data["statements"]) == 25


async def test_liaison_tool_needs_no_ict_source(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """REQ-QA-001: both ICT hosts failing does not affect this tool."""
    upstream = FakeUpstream(fail={DATAHUB_HOST: "http_500", DATA360_HOST: "timeout"})
    async with gateway(tmp_path, monkeypatch, upstream=upstream) as gw:
        env = await gw.call(TOOL, study_group="SG13")
    assert env.error is None and ids(env) == [2294, 2207, 2204, 2147]
