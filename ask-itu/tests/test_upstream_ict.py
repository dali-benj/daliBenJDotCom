"""ICT provider tests (REQ-FN-101..104, REQ-SW-001, REQ-FN-106, ADR-007). No network.

Three parts:

1. the pure logic shared by both providers (code crosswalk, ranking, total series, comparison);
2. `Data360Provider` against the recordings of the live World Bank Data360 API;
3. `DataHubV2Provider` against payloads built from a third party's description of the ITU API.
   CONTRACT UNVERIFIED FROM THE BUILD MACHINE: those tests show that the client matches the
   description, not that the description matches the real API.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

import httpx
import pytest

from mcp_server.upstream.cache import ApiCache, CacheMiss, Fetched, Policy
from mcp_server.upstream.data360 import UNIT_LABELS, Data360Provider, datahub_code_ids
from mcp_server.upstream.datahub import DATA360_CODES, DataHubV2Provider
from mcp_server.upstream.http import DATA360_HOST, DATAHUB_HOST, UpstreamClient, UpstreamError, allowed_hosts
from mcp_server.upstream.ict import (
    REFUSAL_MEMORY_S,
    IctProvider,
    IctSource,
    IctUnavailable,
    Indicator,
    Observation,
    choose_total_series,
    compare_latest,
    find_indicator,
    rank_indicators,
    search_terms,
    topic_names,
)
from mcp_server.upstream.parsing import dicts, integer, number_or_label, text, year
from one_itu_common.db import RuntimeDB
from test_upstream_fakes import FakeUpstream, settings_for

pytestmark = pytest.mark.anyio


@dataclass
class Providers:
    data360: Data360Provider
    datahub: DataHubV2Provider
    upstream: FakeUpstream


@asynccontextmanager
async def providers(tmp_path: Path, *, datahub: str = "forbidden") -> AsyncIterator[Providers]:
    upstream = FakeUpstream(datahub=datahub)
    settings = settings_for(tmp_path)
    http = UpstreamClient(settings, allowed_hosts("auto"), transport=httpx.MockTransport(upstream), retry_delay_s=0)
    db = RuntimeDB(tmp_path / "runtime.db")
    cache = ApiCache(db, stale_retention_days=settings.stale_retention_days)
    try:
        yield Providers(Data360Provider(http, cache, settings), DataHubV2Provider(http, cache, settings), upstream)
    finally:
        await http.aclose()
        db.close()


def obs(iso3: str, year_: int, value: float | None, **fields: object) -> Observation:
    return Observation(indicator="X", iso3=iso3, year=year_, value=value, **fields)


# --------------------------------------------------------------------------------------
# 1. Pure logic
# --------------------------------------------------------------------------------------

CATALOG = [
    Indicator(code="IT_NET_USER", name="Individuals using the Internet", unit="Percentage", other_codes=("11624",),
              topics=("Digital Adoption",), description="Share of the population that used the Internet."),
    Indicator(code="MOB_COV_4G", name="Population coverage, at least 4G", other_codes=("19306", "100095"),
              topics=("Telecom Networks",)),
    Indicator(code="MOB_COV_5G", name="Population coverage, at least 5G", other_codes=("34236", "100095"),
              topics=("Telecom Networks",)),
    Indicator(code="IT_CEL_SETS", name="Mobile-cellular subscriptions", other_codes=("193",),
              topics=("Telecom Subscriptions",)),
]


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        ("IT_NET_USER", ["IT_NET_USER"]),
        ("it_net_user", ["IT_NET_USER"]),
        (" IT_NET_USER ", ["IT_NET_USER"]),
        ("11624", ["IT_NET_USER"]),               # crosswalk from the ITU DataHub codeID
        ("34236", ["MOB_COV_5G"]),
        ("100095", ["MOB_COV_4G", "MOB_COV_5G"]),  # a collection id names several indicators
        ("NOPE", []),
        ("1162", []),                              # no prefix matching
    ],
)
def test_find_indicator(code: str, expected: list[str]):
    assert [ind.code for ind in find_indicator(CATALOG, code)] == expected


def test_search_terms_drop_stopwords_and_plurals():
    assert search_terms("Users of the Internet") == ["user", "internet"]
    assert search_terms("access") == ["access"]
    assert search_terms("the of and") == []
    assert search_terms("%%% ---") == []


def test_ranking_is_deterministic_and_puts_full_matches_first():
    ranked = rank_indicators(CATALOG, "internet users")
    assert ranked[0].code == "IT_NET_USER"
    assert rank_indicators(CATALOG, "internet users") == ranked
    assert [ind.code for ind in rank_indicators(CATALOG, "coverage")] == ["MOB_COV_4G", "MOB_COV_5G"]  # tie: by code
    assert rank_indicators(CATALOG, "zebra") == []


def test_ranking_finds_an_indicator_by_either_code():
    assert rank_indicators(CATALOG, "11624")[0].code == "IT_NET_USER"
    assert rank_indicators(CATALOG, "mob_cov_5g")[0].code == "MOB_COV_5G"


def test_topic_filter_is_a_case_insensitive_substring_of_the_topic_name():
    assert [ind.code for ind in rank_indicators(CATALOG, "coverage subscriptions", "telecom net")] == ["MOB_COV_4G", "MOB_COV_5G"]
    assert rank_indicators(CATALOG, "coverage", "Affordability") == []
    assert topic_names(CATALOG) == ["Digital Adoption", "Telecom Networks", "Telecom Subscriptions"]


def test_total_series_excludes_breakdowns_and_is_sorted_by_year():
    rows = [obs("KEN", 2023, 30.0), obs("KEN", 2022, 28.0), obs("KEN", 2023, 25.0, breakdown="SEX=F")]
    choice = choose_total_series(rows)
    assert [(o.year, o.value) for o in choice.observations] == [(2022, 28.0), (2023, 30.0)]
    assert choice.breakdowns == []


def test_total_series_prefers_a_relative_unit_and_names_the_others():
    rows = [
        obs("KEN", 2023, 66_000_000, unit="Subscriptions", unit_code="SB"),
        obs("KEN", 2024, 71_375_093, unit="Subscriptions", unit_code="SB"),
        obs("KEN", 2022, 61_000_000, unit="Subscriptions", unit_code="SB"),
        obs("KEN", 2024, 126.48, unit="Subscriptions per 100 inhabitants", unit_code="SB_10P2_HB"),
    ]
    choice = choose_total_series(rows)
    assert (choice.unit, choice.other_units) == ("Subscriptions per 100 inhabitants", ["Subscriptions"])
    assert [o.value for o in choice.observations] == [126.48]


def test_without_a_relative_unit_the_unit_with_most_observations_wins():
    rows = [
        obs("KEN", 2023, 1.0, unit="US dollars", unit_code="USD"),
        obs("KEN", 2024, 2.0, unit="US dollars", unit_code="USD"),
        obs("KEN", 2024, 3.0, unit="Purchasing power parity dollars", unit_code="PPP"),
    ]
    assert choose_total_series(rows).unit == "US dollars"


def test_indicator_with_breakdowns_only_has_no_total_series():
    rows = [obs("KEN", 2023, 1.0, breakdown="COMP_BREAKDOWN_1=BASIC"), obs("KEN", 2023, 2.0, breakdown="COMP_BREAKDOWN_1=ABOVE_BASIC")]
    choice = choose_total_series(rows)
    assert choice.observations == []
    assert choice.breakdowns == ["COMP_BREAKDOWN_1=ABOVE_BASIC", "COMP_BREAKDOWN_1=BASIC"]


def test_comparison_flags_different_latest_years_and_never_moves_a_value():
    rows = [obs("KEN", 2023, 1.2), obs("KEN", 2024, 14.0), obs("MAR", 2022, 0.0), obs("MAR", 2023, 0.0)]
    result = compare_latest(rows, ["KEN", "MAR"])
    assert {iso3: (o.year, o.value) for iso3, o in result.latest.items()} == {"KEN": (2024, 14.0), "MAR": (2023, 0.0)}
    assert result.year_mismatch
    assert result.latest_common_year == 2023
    assert {iso3: o.value for iso3, o in result.common.items()} == {"KEN": 1.2, "MAR": 0.0}


def test_comparison_with_the_same_latest_year_has_no_mismatch():
    result = compare_latest([obs("KEN", 2024, 1.0), obs("MAR", 2024, 2.0), obs("MAR", 2020, 3.0)], ["KEN", "MAR"])
    assert not result.year_mismatch and result.latest_common_year == 2024 and result.missing == []


def test_comparison_reports_missing_countries_and_no_common_year():
    result = compare_latest([obs("KEN", 2024, 1.0), obs("MAR", 2019, 2.0)], ["KEN", "FRA", "MAR"])
    assert result.missing == ["FRA"]
    assert result.year_mismatch and result.latest_common_year is None and result.common == {}


def test_comparison_of_one_country_with_data_has_no_common_year():
    result = compare_latest([obs("KEN", 2024, 1.0)], ["KEN", "MAR"])
    assert (result.missing, result.year_mismatch, result.latest_common_year) == (["MAR"], False, None)


def test_defensive_readers_turn_bad_fields_into_none():
    assert (text("  a "), text(""), text(None), text(5)) == ("a", None, None, None)
    assert dicts([{"a": 1}, "x", None]) == [{"a": 1}] and dicts("x") == [] and dicts(None) == []
    assert (integer(7), integer("42"), integer(True), integer("4.2"), integer(None)) == (7, 42, None, None, None)
    assert (year("2024"), year(2024), year("2024-01-01"), year("n/a"), year(None)) == (2024, 2024, 2024, None, None)
    assert number_or_label("34.976225") == (34.976225, None)
    assert number_or_label(14) == (14.0, None)
    assert number_or_label("Monopoly") == (None, "Monopoly")
    assert number_or_label("NaN") == (None, "NaN")
    assert [number_or_label(v) for v in (None, True, [], {}, "")] == [(None, None)] * 5


# --------------------------------------------------------------------------------------
# Provider selection
# --------------------------------------------------------------------------------------


class StubProvider:
    def __init__(self, name: str) -> None:
        self.source_system = name
        self.display_name = name
        self.error: UpstreamError | None = None
        self.cached = False
        self.policies: list[Policy] = []

    async def answer(self, policy: Policy) -> str:
        self.policies.append(policy)
        if policy == "cached_only":
            if not self.cached:
                raise CacheMiss("none")
            return f"{self.display_name} (stored)"
        if self.error is not None:
            raise self.error
        return self.display_name


class Monotonic:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


async def op(provider: IctProvider, policy: Policy) -> str:
    return await provider.answer(policy)


@pytest.fixture
def stubs() -> tuple[StubProvider, StubProvider]:
    return StubProvider("datahub"), StubProvider("data360")


async def test_auto_uses_the_itu_datahub_when_it_answers(stubs):
    datahub, data360 = stubs
    routed = await IctSource("auto", datahub=datahub, data360=data360).call(op)
    assert (routed.value, routed.provider, routed.notices) == ("datahub", datahub, [])
    assert data360.policies == []


@pytest.mark.parametrize(
    "error",
    [
        UpstreamError("refused", DATAHUB_HOST, status=403),
        UpstreamError("server_error", DATAHUB_HOST, status=500),
        UpstreamError("timeout", DATAHUB_HOST),
        UpstreamError("unparseable", DATAHUB_HOST),
        UpstreamError("network", DATAHUB_HOST),
    ],
    ids=lambda e: e.kind,
)
async def test_auto_falls_back_to_the_mirror_and_names_the_reason(stubs, error: UpstreamError):
    datahub, data360 = stubs
    datahub.error = error
    routed = await IctSource("auto", datahub=datahub, data360=data360).call(op)
    assert (routed.value, routed.provider) == ("data360", data360)
    assert len(routed.notices) == 1
    assert error.reason in routed.notices[0] and "World Bank Data360 mirror" in routed.notices[0]
    assert datahub.policies == ["fetch_only"]  # an expired ITU entry is not served while the mirror can answer


async def test_auto_remembers_a_refusal_for_fifteen_minutes(stubs):
    datahub, data360 = stubs
    datahub.error = UpstreamError("refused", DATAHUB_HOST, status=403)
    clock = Monotonic()
    source = IctSource("auto", datahub=datahub, data360=data360, monotonic=clock)
    await source.call(op)
    clock.now += REFUSAL_MEMORY_S - 1
    remembered = await source.call(op)
    assert len(datahub.policies) == 1  # not tried again
    assert "15 minutes" in remembered.notices[0] and "HTTP 403" in remembered.notices[0]

    clock.now += 1
    datahub.error = None
    recovered = await source.call(op)
    assert (recovered.provider, recovered.notices) == (datahub, [])
    assert REFUSAL_MEMORY_S == 900


async def test_auto_serves_a_stored_itu_answer_when_both_sources_fail(stubs):
    datahub, data360 = stubs
    datahub.error = UpstreamError("refused", DATAHUB_HOST, status=403)
    data360.error = UpstreamError("server_error", DATA360_HOST, status=503)
    datahub.cached = True
    routed = await IctSource("auto", datahub=datahub, data360=data360).call(op)
    assert (routed.value, routed.provider) == ("datahub (stored)", datahub)
    assert datahub.policies == ["fetch_only", "cached_only"]


async def test_auto_reports_the_mirror_failure_when_nothing_is_stored(stubs):
    datahub, data360 = stubs
    datahub.error = UpstreamError("refused", DATAHUB_HOST, status=403)
    data360.error = UpstreamError("timeout", DATA360_HOST)
    with pytest.raises(IctUnavailable) as caught:
        await IctSource("auto", datahub=datahub, data360=data360).call(op)
    assert caught.value.provider is data360 and caught.value.error is data360.error
    assert "HTTP 403" in caught.value.notices[0]


async def test_strict_modes_use_one_provider_only(stubs):
    datahub, data360 = stubs
    datahub.error = UpstreamError("refused", DATAHUB_HOST, status=403)
    with pytest.raises(IctUnavailable) as caught:
        await IctSource("datahub", datahub=datahub, data360=None).call(op)
    assert caught.value.provider is datahub and caught.value.notices == []
    routed = await IctSource("data360", datahub=None, data360=data360).call(op)
    assert (routed.provider, routed.notices, data360.policies) == (data360, [], ["fetch_or_stale"])


# --------------------------------------------------------------------------------------
# 2. World Bank Data360 (recorded contract)
# --------------------------------------------------------------------------------------


async def test_data360_catalog_has_the_39_recorded_indicators(tmp_path: Path):
    async with providers(tmp_path) as p:
        catalog = await p.data360.catalog("fetch_or_stale")
    by_code = {ind.code: ind for ind in catalog.value}
    assert len(by_code) == 39 and catalog.status == "LIVE"
    users = by_code["IT_NET_USER"]
    assert users.name == "Percentage of individuals using the internet (ITU)"
    assert users.other_codes == ("11624",)
    assert users.source_url == "https://datahub.itu.int/data/?i=11624"
    assert (users.licence, users.version_date) == ("CC BY-NC-SA 3.0 IGO", "2026-04-03")
    assert users.first_year is not None and users.last_year is not None and users.first_year < users.last_year
    assert by_code["MOB_COV_4G"].other_codes == ("19306", "100095")


async def test_crosswalk_table_of_the_datahub_client_agrees_with_the_recorded_catalog(tmp_path: Path):
    async with providers(tmp_path) as p:
        catalog = (await p.data360.catalog("fetch_or_stale")).value
    owners: dict[str, list[str]] = defaultdict(list)
    for indicator in catalog:
        for code_id in indicator.other_codes:
            owners[code_id].append(indicator.code)
    assert {code_id: codes[0] for code_id, codes in owners.items() if len(codes) == 1} == DATA360_CODES
    assert len(DATA360_CODES) == 25
    # Identifiers that name several indicators are not in the table: they stay ambiguous.
    assert sorted(code_id for code_id, codes in owners.items() if len(codes) > 1) == ["100007", "100045", "100095", "242"]
    assert [ind.code for ind in find_indicator(catalog, "242")] == ["INT_BAND_PER_USR", "INT_BAND_PER_PS", "INT_CONN_BAND"]


def test_datahub_ids_are_read_from_itu_source_links_only():
    assert datahub_code_ids("https://datahub.itu.int/data/?i=100095&s=19306") == ("19306", "100095")
    assert datahub_code_ids("https://datahub.itu.int/data/?i=11624") == ("11624",)
    assert datahub_code_ids("https://example.org/data/?i=11624") == ()
    assert datahub_code_ids("https://datahub.itu.int/data/?i=abc") == ()
    assert datahub_code_ids(None) == ()


async def test_data360_series_keeps_units_breakdowns_and_published_values(tmp_path: Path):
    async with providers(tmp_path) as p:
        catalog = (await p.data360.catalog("fetch_or_stale")).value
        indicator = find_indicator(catalog, "IT_NET_USER")
        fetched = await p.data360.observations(indicator, ["KEN"], "fetch_or_stale")
    assert len(fetched.value) == 49  # 25 totals plus sex, age and urban/rural series, as recorded
    totals = choose_total_series(fetched.value)
    assert len(totals.observations) == 25
    latest = totals.observations[-1]
    assert (latest.iso3, latest.year, latest.value, latest.unit, latest.unit_code) == (
        "KEN", 2024, 34.976225, "Percentage of population", "PT_POP",
    )
    assert {o.breakdown for o in fetched.value if o.breakdown} >= {"SEX=F", "SEX=M", "URBANISATION=RUR"}
    assert fetched.url == f"https://{DATA360_HOST}/data360/data?DATABASE_ID=ITU_DH&INDICATOR=IT_NET_USER&REF_AREA=KEN"


async def test_data360_sends_one_request_for_several_indicators_and_countries(tmp_path: Path):
    async with providers(tmp_path) as p:
        catalog = (await p.data360.catalog("fetch_or_stale")).value
        wanted = [ind for ind in catalog if ind.code in {"MOB_COV_5G", "IT_CEL_SETS"}]
        fetched = await p.data360.observations(wanted, ["MAR", "KEN"], "fetch_or_stale")
        calls = [c for c in p.upstream.calls if c.path == "/data360/data"]
    assert len(calls) == 1
    assert calls[0].params == {"DATABASE_ID": "ITU_DH", "INDICATOR": "IT_CEL_SETS,MOB_COV_5G", "REF_AREA": "KEN,MAR"}
    assert {(o.indicator, o.iso3) for o in fetched.value} == {
        ("MOB_COV_5G", "KEN"), ("MOB_COV_5G", "MAR"), ("IT_CEL_SETS", "KEN"), ("IT_CEL_SETS", "MAR"),
    }


async def test_data360_reads_every_page(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("mcp_server.upstream.data360._PAGE_ROWS", 20)
    async with providers(tmp_path) as p:
        p.upstream.data360.page_size = 20
        catalog = (await p.data360.catalog("fetch_or_stale")).value
        fetched = await p.data360.observations(find_indicator(catalog, "IT_NET_USER"), ["KEN"], "fetch_or_stale")
        skips = [c.params.get("skip") for c in p.upstream.calls if c.path == "/data360/data"]
    assert len(fetched.value) == 49
    assert skips == [None, "20", "40"]


async def test_data360_refuses_an_answer_larger_than_it_is_prepared_to_read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("mcp_server.upstream.data360._PAGE_ROWS", 5)
    async with providers(tmp_path) as p:
        p.upstream.data360.page_size = 5
        catalog = (await p.data360.catalog("fetch_or_stale")).value
        with pytest.raises(UpstreamError) as caught:  # 49 rows need 10 pages; the limit is 6
            await p.data360.observations(find_indicator(catalog, "IT_NET_USER"), ["KEN"], "fetch_or_stale")
    assert caught.value.kind == "unparseable"


async def test_data360_unknown_country_is_an_empty_series_not_an_error(tmp_path: Path):
    async with providers(tmp_path) as p:
        catalog = (await p.data360.catalog("fetch_or_stale")).value
        fetched = await p.data360.observations(find_indicator(catalog, "IT_NET_USER"), ["ATA"], "fetch_or_stale")
    assert fetched.value == [] and fetched.status == "LIVE"


async def test_data360_methodology_reads_the_recorded_metadata(tmp_path: Path):
    async with providers(tmp_path) as p:
        catalog = (await p.data360.catalog("fetch_or_stale")).value
        fetched = await p.data360.methodology(find_indicator(catalog, "MOB_COV_4G")[0], "fetch_or_stale")
    meta = fetched.value
    assert meta.name == "Population coverage, at least 4G"
    assert meta.definition.startswith("Percentage of inhabitants that are within range of at least a 4G/ LTE")
    assert meta.unit == "Percentage of population" and meta.periodicity == "Annual"
    assert (meta.licence_name, meta.licence_url) == ("CC BY-NC-SA 3.0 IGO", "https://creativecommons.org/licenses/by-nc-sa/3.0/igo/")
    assert meta.source_organization == "International Telecommunication Union (ITU)"
    assert meta.version_date == "2026-04-03"
    assert meta.caveats and meta.caveats[0].startswith("Limitation: ")


@pytest.mark.parametrize(
    "body",
    [{"value": "not a list"}, {"count": 0}, ["a list, not an object"], {"value": []}, {"value": [{"series_description": None}]}],
)
async def test_data360_catalog_with_an_unexpected_shape_is_an_upstream_error(tmp_path: Path, body: object):
    async with providers(tmp_path) as p:
        p.upstream.data360.catalog["body_json"] = body
        with pytest.raises(UpstreamError) as caught:
            await p.data360.catalog("fetch_or_stale")
    assert caught.value.kind == "unparseable"


def test_data360_attribution_names_the_mirror_the_licence_and_the_version_date():
    provider = Data360Provider(None, None, None)
    indicator = Indicator(code="X", name="x", licence="CC BY-NC-SA 3.0 IGO", version_date="2026-04-03")
    [notice] = provider.attribution([indicator])
    assert "ITU DataHub dataset as republished by the World Bank Data360 API" in notice
    assert "CC BY-NC-SA 3.0 IGO" in notice and "version date 2026-04-03" in notice
    [bare] = provider.attribution([Indicator(code="Y", name="y")])
    assert "version date not stated" in bare and "licence not stated" in bare
    assert provider.source_system == "WB_DATA360_ITU_DH"


def test_unit_labels_cover_the_unit_codes_seen_in_the_recordings():
    assert {"PT_POP", "SB", "SB_10P2_HB"} <= set(UNIT_LABELS)


# --------------------------------------------------------------------------------------
# 3. ITU DataHub API v2. CONTRACT UNVERIFIED FROM THE BUILD MACHINE.
# --------------------------------------------------------------------------------------


async def test_datahub_contract_unverified_catalog_flattens_the_category_tree(tmp_path: Path):
    """Contract unverified from the build machine: payload built from the third-party description."""
    async with providers(tmp_path, datahub="contract") as p:
        catalog = await p.datahub.catalog("fetch_or_stale")
    assert [(ind.code, ind.name) for ind in catalog.value] == [
        ("11624", "Individuals using the Internet"),
        ("34236", "Population covered by at least a 5G mobile network"),
    ]  # the malformed item is skipped
    users = catalog.value[0]
    assert users.topics == ("Connectivity", "Internet use")
    assert users.other_codes == ("IT_NET_USER",)
    assert users.source_url == "https://datahub.itu.int/data/?i=11624"
    assert [ind.code for ind in find_indicator(catalog.value, "IT_NET_USER")] == ["11624"]
    assert [ind.code for ind in find_indicator(catalog.value, "mob_cov_5g")] == ["34236"]


async def test_datahub_contract_unverified_series_parses_string_values_per_country(tmp_path: Path):
    """Contract unverified from the build machine: `answer[0].value` is a string, one request per country."""
    async with providers(tmp_path, datahub="contract") as p:
        catalog = (await p.datahub.catalog("fetch_or_stale")).value
        fetched = await p.datahub.observations(find_indicator(catalog, "11624"), ["KEN", "MAR"], "fetch_or_stale")
        paths = sorted(c.path for c in p.upstream.calls)
    kenya = choose_total_series([o for o in fetched.value if o.iso3 == "KEN"]).observations
    assert [(o.year, o.value, o.unit) for o in kenya] == [(2022, 29.405899, "%"), (2023, 32.0704, "%"), (2024, 34.976225, "%")]
    assert kenya[0].note == "Source: Communications Authority of Kenya."
    assert paths == [
        "/v2/data/bycode/11624/byiso/KEN", "/v2/data/bycode/11624/byiso/MAR",
        "/v2/dictionaries/getbyid/11624", "/v2/dictionaries/getcategories",
    ]
    assert "2 requests" in fetched.endpoint and fetched.url is None


async def test_datahub_contract_unverified_parses_the_example_of_the_third_party_description(tmp_path: Path):
    """Contract unverified from the build machine: the USA records are the description's own example."""
    async with providers(tmp_path, datahub="contract") as p:
        catalog = (await p.datahub.catalog("fetch_or_stale")).value
        fetched = await p.datahub.observations(find_indicator(catalog, "11624"), ["USA"], "fetch_or_stale")
    assert fetched.value and all(o.iso3 == "USA" and o.value is not None for o in fetched.value)
    assert fetched.url == f"https://{DATAHUB_HOST}/v2/data/bycode/11624/byiso/USA"


async def test_datahub_contract_unverified_unknown_country_is_an_empty_series(tmp_path: Path):
    """Contract unverified from the build machine: an unknown pair is described as HTTP 200 with `[]`."""
    async with providers(tmp_path, datahub="contract") as p:
        catalog = (await p.datahub.catalog("fetch_or_stale")).value
        fetched = await p.datahub.observations(find_indicator(catalog, "11624"), ["FRA"], "fetch_or_stale")
    assert fetched.value == []


async def test_datahub_contract_unverified_methodology_comes_from_the_definition(tmp_path: Path):
    """Contract unverified from the build machine."""
    async with providers(tmp_path, datahub="contract") as p:
        catalog = (await p.datahub.catalog("fetch_or_stale")).value
        users = (await p.datahub.methodology(catalog[0], "fetch_or_stale")).value
        sparse = (await p.datahub.methodology(catalog[1], "fetch_or_stale")).value
    assert users.definition.startswith("Proportion of individuals who used the Internet")
    assert (users.unit, users.first_year, users.last_year, users.countries_covered) == ("%", 2000, 2024, 3)
    assert users.dimensions == ("Sex", "Age")
    assert users.methodology == "Percentage of individuals using the Internet"
    assert users.licence_name is None  # the described API states no licence: nothing is filled in
    assert (sparse.definition, sparse.dimensions, sparse.countries_covered) == (None, (), None)
    assert sparse.source_url == "https://datahub.itu.int/data/?i=34236"


async def test_datahub_contract_unverified_plain_text_500_is_a_sanitized_error(tmp_path: Path):
    """Contract unverified from the build machine: unknown codeID on getbyid is described as a plain-text 500."""
    async with providers(tmp_path, datahub="contract") as p:
        with pytest.raises(UpstreamError) as caught:
            await p.datahub.methodology(Indicator(code="999999", name="unknown"), "fetch_or_stale")
        attempts = [c for c in p.upstream.calls if c.path.endswith("/getbyid/999999")]
    assert (caught.value.kind, caught.value.status) == ("server_error", 500)
    assert "availableCountries" not in str(caught.value)
    assert len(attempts) == 2  # one retry


async def test_datahub_recorded_403_is_a_refusal(tmp_path: Path):
    """Recorded from the build machine on 2026-12-29: every path answers HTTP 403."""
    async with providers(tmp_path) as p:
        with pytest.raises(UpstreamError) as caught:
            await p.datahub.catalog("fetch_only")
        assert len(p.upstream.calls) == 1  # a 403 is not retried
    assert (caught.value.kind, caught.value.status, caught.value.host) == ("refused", 403, DATAHUB_HOST)


@pytest.mark.parametrize("body", [{"not": "a list"}, [], [{"category": "x", "subCategory": "not a list"}], "text"])
async def test_datahub_contract_unverified_catalog_with_an_unexpected_shape_is_an_upstream_error(tmp_path: Path, body: object):
    """Contract unverified from the build machine: any other shape must fail closed, not return an empty catalog."""
    async with providers(tmp_path, datahub="contract") as p:
        p.upstream.itu.categories = body
        with pytest.raises(UpstreamError) as caught:
            await p.datahub.catalog("fetch_or_stale")
    assert caught.value.kind == "unparseable"


async def test_provider_results_are_typed_fetched_records(tmp_path: Path):
    async with providers(tmp_path) as p:
        first = await p.data360.catalog("fetch_or_stale")
        second = await p.data360.catalog("fetch_or_stale")
    assert isinstance(first, Fetched) and (first.status, second.status) == ("LIVE", "CACHE_HIT")
    assert first.value == second.value and first.fetched_utc == second.fetched_utc
    assert first.endpoint.startswith(f"POST https://{DATA360_HOST}/data360/metadata")
