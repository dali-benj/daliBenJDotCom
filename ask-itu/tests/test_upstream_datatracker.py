"""IETF Datatracker client tests (REQ-FN-105, REQ-SW-002). No network.

The fake Datatracker serves the recorded statements, events and groups behind the filter rules
observed on the real API on 2026-12-29, including its traps: a statement repeated once per
matching group, and acronym prefixes that confuse SG2 with SG20 and SG21.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import httpx
import pytest

from mcp_server.upstream import datatracker
from mcp_server.upstream.cache import ApiCache
from mcp_server.upstream.datatracker import (
    DatatrackerClient,
    Group,
    LiaisonQuery,
    StudyGroupError,
    query_terms,
    resolve_study_group,
    study_group_choices,
    title_filter,
)
from mcp_server.upstream.http import DATATRACKER_HOST, UpstreamClient, UpstreamError, allowed_hosts
from one_itu_common.db import RuntimeDB
from test_upstream_fakes import DT, FakeUpstream, load, settings_for

pytestmark = pytest.mark.anyio

CATALOGUE = [
    Group(id=obj["id"], acronym=obj["acronym"], name=obj["name"])
    for obj in load(DT / "groups_itu_catalogue.json")["objects"]
]
SG13 = (81, 1846, 2078, 2079, 2080, 2081, 2082, 2083, 2084, 2085)
ALL_ITU = tuple(sorted(group.id for group in CATALOGUE))


@dataclass
class Harness:
    client: DatatrackerClient
    upstream: FakeUpstream

    async def ids(self, query: LiaisonQuery) -> tuple[list[int], int | None]:
        page = (await self.client.search(query, CATALOGUE)).value
        return [statement.id for statement in page.statements], page.total


@asynccontextmanager
async def harness(tmp_path: Path) -> AsyncIterator[Harness]:
    upstream = FakeUpstream()
    settings = settings_for(tmp_path)
    http = UpstreamClient(settings, allowed_hosts("auto"), transport=httpx.MockTransport(upstream), retry_delay_s=0)
    db = RuntimeDB(tmp_path / "runtime.db")
    try:
        yield Harness(DatatrackerClient(http, ApiCache(db, stale_retention_days=7), settings), upstream)
    finally:
        await http.aclose()
        db.close()


def query(terms: tuple[str, ...] = (), groups: tuple[int, ...] = ALL_ITU, action: bool | None = None,
          since: date | None = None, until: date | None = None, limit: int = 10) -> LiaisonQuery:
    return LiaisonQuery(terms, groups, action, since, until, limit)


# --------------------------------------------------------------------------------------
# Study group resolution
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("spelling", ["SG13", "sg13", "SG 13", "sg-13", "ITU-T SG13", "ITU-T SG 13", "itu-t-sg-13", "Study Group 13", "ITU-T Study Group 13"])
def test_study_group_spellings_select_the_group_and_its_sub_groups(spelling: str):
    selection = resolve_study_group(spelling, CATALOGUE)
    assert selection.ids == SG13
    assert selection.label == "ITU-T SG13 and its sub-groups"
    assert {g.acronym for g in selection.groups} >= {"itu-t-sg-13", "itu-t-sg-13-q7"}


def test_sg2_is_not_confused_with_sg20_or_sg21():
    """The acronym prefix "itu-t-sg-2" also starts itu-t-sg-20 and itu-t-sg-21."""
    acronyms = {group.id: group.acronym for group in CATALOGUE}
    assert acronyms[2103] == "itu-t-sg-20" and acronyms[2571] == "itu-t-sg-21"
    sg2 = resolve_study_group("SG2", CATALOGUE)
    assert sg2.ids == (78, 2073)
    assert resolve_study_group("SG20", CATALOGUE).ids == (2103,)
    assert resolve_study_group("SG21", CATALOGUE).ids == (2571,)
    assert not set(sg2.ids) & {2103, 2571}


def test_bare_study_group_number_means_itu_t_and_says_so_when_itu_d_has_the_same_number():
    selection = resolve_study_group("SG2", CATALOGUE)
    assert selection.notices == ("'SG2' was read as ITU-T Study Group 2. Pass 'ITU-D SG2' for the ITU-D study group.",)
    assert resolve_study_group("ITU-D SG2", CATALOGUE).ids == (2451,)
    assert resolve_study_group("SG13", CATALOGUE).notices == ()


@pytest.mark.parametrize(
    ("value", "ids", "label"),
    [
        ("ITU-R", (1890, 2058, 2059, 2060, 2061, 2157), "ITU-R (all its groups)"),
        ("itu-r", (1890, 2058, 2059, 2060, 2061, 2157), "ITU-R (all its groups)"),
        ("ITU-D", (2451,), "ITU-D (all its groups)"),
        ("WP5D", (2059,), "ITU-R-WP5D"),
        ("wp 5d", (2059,), "ITU-R-WP5D"),
        ("TSAG", (82,), "ITU-T TSAG"),
        ("itu-t-jca-imt2020", (2339,), "ITU-T JCA-IMT2020"),
        ("JCA-IMT2020", (2339,), "ITU-T JCA-IMT2020"),
    ],
)
def test_sectors_and_named_groups(value: str, ids: tuple[int, ...], label: str):
    selection = resolve_study_group(value, CATALOGUE)
    assert (selection.ids, selection.label) == (ids, label)


def test_itu_t_and_itu_cover_the_recorded_catalogue():
    assert len(CATALOGUE) == 82
    assert len(resolve_study_group("ITU-T", CATALOGUE).ids) == 74
    assert resolve_study_group("ITU", CATALOGUE).ids == ALL_ITU


@pytest.mark.parametrize(("value", "close"), [("SG99", ["SG9"]), ("SG1", None), ("banana", []), ("ITU-R SG5", None), ("", []), ("-- !", [])])
def test_unknown_group_is_refused_with_the_valid_choices(value: str, close: list[str] | None):
    with pytest.raises(StudyGroupError) as caught:
        resolve_study_group(value, CATALOGUE)
    assert caught.value.choices[:5] == ["ITU-T", "ITU-R", "ITU-D", "SG2", "SG3"]
    assert "SG13" in caught.value.choices and "ITU-D SG2" in caught.value.choices and "ITU-T TSAG" in caught.value.choices
    if close is not None:
        assert caught.value.close == close


def test_choices_list_each_study_group_once():
    choices = study_group_choices(CATALOGUE)
    assert len(choices) == len(set(choices))
    assert "SG1" not in choices  # no ITU-T SG1 exists in the Datatracker


# --------------------------------------------------------------------------------------
# Search words
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "terms"),
    [
        ("IMT roadmap", ("IMT", "roadmap")),
        ("liaison statements about the IMT-2030 roadmap", ("IMT-2030", "roadmap")),
        ("  5G,  5g; (5G)  ", ("5G", "5g")),
        ("Y.2326", ("Y.2326",)),
        ("G.709.", ("G.709",)),
        ("the of and", ()),
        ("(.*)+$ [a-z]{2,} \\d | ^", ("a-z", "2", "d")),
        ("a b c d e f g h", ("b", "c", "d", "e", "f", "g")),
        ("", ()),
        (None, ()),
    ],
)
def test_query_terms_keep_plain_words_only(text: str | None, terms: tuple[str, ...]):
    assert query_terms(text) == terms


def test_title_filter_uses_a_substring_for_one_word_and_lookaheads_for_several():
    assert title_filter(["IMT"]) == {"title__icontains": "IMT"}
    assert title_filter(["IMT", "roadmap"]) == {"title__iregex": "(?=.*IMT)(?=.*roadmap)"}
    assert title_filter(["Y.2326", "C++"]) == {"title__iregex": r"(?=.*Y\.2326)(?=.*C\+\+)"}


def test_cache_parameters_ignore_word_case_and_group_order():
    one = LiaisonQuery(("IMT", "Roadmap"), (2, 1), True, date(2026, 1, 1), None, 10)
    two = LiaisonQuery(("roadmap", "imt"), (1, 2), True, date(2026, 1, 1), None, 10)
    assert one.cache_params() == two.cache_params()
    assert one.cache_params() != LiaisonQuery(("IMT", "Roadmap"), (2, 1), True, date(2026, 1, 1), None, 11).cache_params()


# --------------------------------------------------------------------------------------
# Client
# --------------------------------------------------------------------------------------


async def test_group_catalogue_is_read_once_and_cached(tmp_path: Path):
    async with harness(tmp_path) as h:
        first = await h.client.itu_groups()
        second = await h.client.itu_groups()
        calls = h.upstream.calls_to(DATATRACKER_HOST)
    assert sorted(first.value, key=lambda g: g.id) == sorted(CATALOGUE, key=lambda g: g.id)
    assert (first.status, second.status, len(calls)) == ("LIVE", "CACHE_HIT", 1)
    assert calls[0].params == {"acronym__istartswith": "itu", "limit": "200", "offset": "0"}


async def test_newest_posted_first_without_duplicates(tmp_path: Path):
    """Statement 2294 went to three ITU groups: the API lists it three times, the client once."""
    async with harness(tmp_path) as h:
        ids, total = await h.ids(query())
    assert ids == [2296, 2294, 2207, 2204, 2160, 2147, 2019, 1981, 1711, 1703]
    assert total == 13
    assert len(ids) == len(set(ids))


async def test_statement_between_two_non_itu_bodies_is_not_returned(tmp_path: Path):
    async with harness(tmp_path) as h:
        assert 2291 in h.upstream.datatracker.statements  # IETF CCAMP to the OIF
        ids, _ = await h.ids(query(limit=25))
    assert 2291 not in ids and len(ids) == 13


async def test_group_filter_matches_senders_and_recipients(tmp_path: Path):
    async with harness(tmp_path) as h:
        page = (await h.client.search(query(groups=SG13, limit=25), CATALOGUE)).value
    assert [s.id for s in page.statements] == [2294, 2207, 2204, 2147] and page.total == 4
    to_sg13, from_sg13 = page.statements[0], page.statements[1]
    assert "ITU-T SG 13" in to_sg13.to_groups and to_sg13.from_groups == ("Benchmarking & Performance Measurements",)
    assert from_sg13.from_groups == ("ITU-T SG 13",)
    assert from_sg13.to_groups == ("Common Control and Measurement Plane", "Operations and Management Area Working Group")


async def test_posted_date_comes_from_the_posted_event(tmp_path: Path):
    async with harness(tmp_path) as h:
        page = (await h.client.search(query(groups=SG13), CATALOGUE)).value
    by_id = {s.id: s for s in page.statements}
    assert (by_id[2204].posted_utc, by_id[2204].posted_date, by_id[2204].date_from) == ("2026-07-21T06:13:43Z", "2026-07-21", "posted")
    assert (by_id[2204].deadline, by_id[2204].purpose, by_id[2204].tags, by_id[2204].state) == ("2026-09-30", "action", ("taken",), "posted")


@pytest.mark.parametrize(
    ("action", "expected"),
    [(True, [2204, 2160, 2019, 1981]), (False, [2296, 2294, 2207, 2147, 1711, 1703, 1702, 216, 53]), (None, 13)],
)
async def test_action_required_maps_to_the_purpose(tmp_path: Path, action: bool | None, expected: list[int] | int):
    async with harness(tmp_path) as h:
        page = (await h.client.search(query(action=action, limit=25), CATALOGUE)).value
    if isinstance(expected, int):
        assert len(page.statements) == expected
    else:
        assert [s.id for s in page.statements] == expected
        assert all((s.purpose == "action") is action for s in page.statements)


async def test_date_range_is_inclusive_on_both_days(tmp_path: Path):
    async with harness(tmp_path) as h:
        assert await h.ids(query(since=date(2026, 7, 21), until=date(2026, 7, 24))) == ([2207, 2204], 2)
        assert await h.ids(query(since=date(2026, 7, 22), until=date(2026, 7, 23))) == ([], 0)
        assert await h.ids(query(since=date(2026, 11, 5))) == ([2296], 1)
        assert (await h.ids(query(until=date(2005, 1, 14))))[0] == [53]


async def test_title_words_must_all_occur(tmp_path: Path):
    async with harness(tmp_path) as h:
        assert await h.ids(query(("IMT",))) == ([2160, 2019, 1981, 1711, 1703, 1702], 6)
        assert await h.ids(query(("imt", "ROADMAP"))) == ([2160, 2019, 1981], 3)
        assert await h.ids(query(("IMT", "roadmap"), since=date(2025, 6, 1))) == ([2160, 2019], 2)
        assert await h.ids(query(("IMT", "roadmap"), action=False)) == ([], 0)
        assert await h.ids(query(("zebra",))) == ([], 0)


async def test_both_plans_agree_on_dates_and_order(tmp_path: Path):
    async with harness(tmp_path) as h:
        by_date = (await h.client.search(query(groups=SG13), CATALOGUE)).value
        by_title = (await h.client.search(query(("LS",), groups=SG13), CATALOGUE)).value
    dated = {s.id: s.posted_utc for s in by_date.statements}
    assert [s.id for s in by_title.statements] == [2207, 2204, 2147]
    assert all(dated[s.id] == s.posted_utc for s in by_title.statements)


async def test_itu_r_since_2023_is_an_empty_result(tmp_path: Path):
    itu_r = resolve_study_group("ITU-R", CATALOGUE).ids
    async with harness(tmp_path) as h:
        assert await h.ids(query(groups=itu_r, since=date(2023, 1, 1))) == ([], 0)
        assert (await h.ids(query(groups=itu_r, limit=25)))[0] == [1711, 1703, 1702, 216, 53]


async def test_pages_are_read_with_computed_offsets_until_enough_statements_are_seen(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(datatracker, "_PAGE", 2)
    async with harness(tmp_path) as h:
        ids, total = await h.ids(query(limit=3))
        events = [c for c in h.upstream.calls if c.path.endswith("/liaisonstatementevent/")]
    assert ids == [2296, 2294, 2207]
    assert total is None  # not every page was read, so no exact count is claimed
    sent = [(c.params.get("statement__from_groups__in") is not None, c.params["offset"]) for c in events]
    assert sent == [(True, "0"), (True, "2"), (False, "0"), (False, "2"), (False, "4")]
    assert all(c.params["limit"] == "2" for c in events)


async def test_title_plan_reports_no_exact_count_when_pages_remain(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(datatracker, "_PAGE", 1)
    monkeypatch.setattr(datatracker, "_MAX_PAGES", 2)
    async with harness(tmp_path) as h:
        ids, total = await h.ids(query(("IMT",)))
    assert total is None and ids == [2160, 2019]


async def test_search_is_cached_for_the_same_filters(tmp_path: Path):
    async with harness(tmp_path) as h:
        first = await h.client.search(query(("IMT", "roadmap")), CATALOGUE)
        seen = len(h.upstream.calls)
        second = await h.client.search(query(("roadmap", "imt")), CATALOGUE)
        assert len(h.upstream.calls) == seen
    assert (first.status, second.status) == ("LIVE", "CACHE_HIT") and first.value == second.value


async def test_only_whitelisted_filters_are_sent(tmp_path: Path):
    async with harness(tmp_path) as h:
        for q in (query(), query(action=True, since=date(2026, 1, 1), until=date(2026, 12, 1)), query(("IMT", "roadmap"), action=False)):
            await h.client.search(q, CATALOGUE)
        sent = {(c.path, key) for c in h.upstream.calls for key in c.params}
        with pytest.raises(ValueError, match="whitelist"):
            await h.client._get(datatracker.STATEMENTS_URL, {"title__regex": "x"}, datatracker._STATEMENT_FILTERS)
    assert {key for path, key in sent if path.endswith("/liaisonstatement/")} <= datatracker._STATEMENT_FILTERS
    assert {key for path, key in sent if path.endswith("/liaisonstatementevent/")} <= datatracker._EVENT_FILTERS
    assert {key for path, key in sent if path.endswith("/group/group/")} <= datatracker._GROUP_FILTERS


@pytest.mark.parametrize("body", [b"[]", b'{"objects": "none"}', b'{"meta": {}}', b"<!DOCTYPE html><html>"])
async def test_unexpected_answer_is_an_upstream_error(tmp_path: Path, body: bytes):
    settings = settings_for(tmp_path)
    transport = httpx.MockTransport(lambda request: httpx.Response(200, content=body))
    http = UpstreamClient(settings, allowed_hosts("auto"), transport=transport, retry_delay_s=0)
    client = DatatrackerClient(http, ApiCache(None, stale_retention_days=7), settings)
    with pytest.raises(UpstreamError) as caught:
        await client.itu_groups()
    await http.aclose()
    assert caught.value.kind == "unparseable"


def test_statement_record_has_no_contact_field():
    fields = set(datatracker.Statement.model_fields)
    assert fields == {"id", "title", "from_groups", "to_groups", "posted_utc", "date_from", "deadline", "purpose", "tags", "state"}
