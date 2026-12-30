"""Suite A indicator tools through the MCP layer (REQ-FN-101..104, REQ-SC-002). No network.

Each test calls a tool with an in-memory MCP client on a server that has only Suite A. Upstream
answers come from recordings of the World Bank Data360 API (see tests/test_upstream_fakes.py).
The source mode is `data360` unless a test says otherwise, so results are not mixed with the
fallback notice that tests/test_live_data_resilience.py covers.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from mcp_server.governance import serialized_size
from mcp_server.upstream.http import DATA360_HOST, DATAHUB_HOST
from test_upstream_fakes import FakeUpstream, gateway

pytestmark = pytest.mark.anyio

MIRROR_NOTICE = (
    "Source: the ITU DataHub dataset as republished by the World Bank Data360 API (dataset ITU_DH, "
    "version date 2026-04-03, licence CC BY-NC-SA 3.0 IGO). This is a mirror, not the ITU API itself."
)


def data_calls(upstream: FakeUpstream) -> list[dict[str, str]]:
    return [call.params for call in upstream.calls if call.path == "/data360/data"]


# --------------------------------------------------------------------------------------
# search_ict_indicators (REQ-FN-101)
# --------------------------------------------------------------------------------------


async def test_search_returns_ranked_indicators_with_codes_units_and_provenance(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    async with gateway(tmp_path, monkeypatch, mode="data360") as gw:
        env = await gw.call("search_ict_indicators", query="internet users", limit=3)
    indicators = env.data["indicators"]
    assert [ind["indicator_code"] for ind in indicators] == ["IT_NET_USER", "INT_BAND_PER_USR", "INT_USR_DAY"]
    first = indicators[0]
    assert first["anchor"] == "IT_NET_USER"
    assert first["name"] == "Percentage of individuals using the internet (ITU)"
    assert first["unit"] and first["description"] and len(first["description"]) <= 222
    assert first["other_codes"] == ["11624"]
    assert first["source_url"] == "https://datahub.itu.int/data/?i=11624"
    assert first["years_available"]["start"] < first["years_available"]["end"]
    assert (env.total_available, env.truncated, env.error) == (14, False, None)
    prov = env.provenance
    assert (prov.source_system, prov.cache_status, prov.verification_status) == ("WB_DATA360_ITU_DH", "LIVE", "VERIFIED_EXACT")
    assert prov.document_or_endpoint.startswith(f"POST https://{DATA360_HOST}/data360/metadata")
    assert prov.exact_anchors[:3] == ["IT_NET_USER", "INT_BAND_PER_USR", "INT_USR_DAY"]
    assert env.notices == [MIRROR_NOTICE]


async def test_search_by_topic_and_by_datahub_code(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    async with gateway(tmp_path, monkeypatch, mode="data360") as gw:
        priced = await gw.call("search_ict_indicators", query="price", topic="affordability")
        by_code = await gw.call("search_ict_indicators", query="11624")
    assert [ind["indicator_code"] for ind in priced.data["indicators"]] == ["PRI_DO_MOB", "PRI_FIX_BB_5G", "PRI_HU_VD", "PRI_LU_MOB", "PRI_LU_VD"]
    assert priced.total_available == 5 and priced.data["topic"] == "affordability"
    assert [ind["indicator_code"] for ind in by_code.data["indicators"]] == ["IT_NET_USER"]


async def test_search_without_a_match_is_a_not_found_result_with_the_catalog_boundary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    async with gateway(tmp_path, monkeypatch, mode="data360") as gw:
        env = await gw.call("search_ict_indicators", query="zebra migration")
    assert env.error is None and env.data["indicators"] == [] and env.total_available == 0
    assert env.provenance.verification_status == "NOT_FOUND"
    assert env.data["corpus_boundary"] == {"source": "World Bank Data360 (ITU DataHub dataset)", "indicators_available": 39}
    assert "Affordability" in env.data["available_topics"]


@pytest.mark.parametrize(
    "arguments",
    [{"query": "!!"}, {"query": "the of"}, {"query": "x"}, {"query": "internet", "limit": 0}, {"query": "internet", "limit": 21}, {}],
)
async def test_search_rejects_invalid_arguments_without_calling_upstream(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, arguments: dict):
    async with gateway(tmp_path, monkeypatch, mode="data360") as gw:
        env = await gw.call("search_ict_indicators", **arguments)
        assert gw.upstream.calls == []
    assert env.error.code == "VALIDATION_ERROR" and env.data is None


# --------------------------------------------------------------------------------------
# get_country_indicator_series (REQ-FN-102)
# --------------------------------------------------------------------------------------


async def test_series_returns_the_published_total_series_oldest_first(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    async with gateway(tmp_path, monkeypatch, mode="data360") as gw:
        env = await gw.call("get_country_indicator_series", country="Kenya", indicator_code="IT_NET_USER")
        assert data_calls(gw.upstream) == [{"DATABASE_ID": "ITU_DH", "INDICATOR": "IT_NET_USER", "REF_AREA": "KEN"}]
    assert env.data["country"] == {"iso3": "KEN", "name": "Kenya"}
    assert env.data["indicator"]["code"] == "IT_NET_USER" and "requested_code" not in env.data["indicator"]
    assert env.data["indicator"]["unit"] == "Percentage of population"
    series = env.data["series"]
    assert len(series) == 25 == env.total_available  # the 24 sex, age and urban/rural rows are left out
    assert [point["year"] for point in series] == sorted(point["year"] for point in series)
    assert series[-1] == {
        "year": 2024, "value": 34.976225, "unit": "Percentage of population", "note": None, "anchor": "IT_NET_USER:KEN:2024",
    }
    assert set(series[0]) == {"year", "value", "unit", "note", "anchor"}
    prov = env.provenance
    assert (prov.source_system, prov.cache_status, prov.verification_status) == ("WB_DATA360_ITU_DH", "LIVE", "VERIFIED_EXACT")
    assert prov.document_or_endpoint == f"GET https://{DATA360_HOST}/data360/data?DATABASE_ID=ITU_DH&INDICATOR=IT_NET_USER&REF_AREA=KEN"
    assert "IT_NET_USER:KEN:2024" in prov.exact_anchors and "IT_NET_USER" in prov.exact_anchors
    assert env.notices == [MIRROR_NOTICE]


async def test_series_year_range_is_inclusive_and_filtered_by_the_gateway(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    async with gateway(tmp_path, monkeypatch, mode="data360") as gw:
        env = await gw.call("get_country_indicator_series", country="KEN", indicator_code="IT_NET_USER", start_year=2022, end_year=2023)
        only_start = await gw.call("get_country_indicator_series", country="KEN", indicator_code="IT_NET_USER", start_year=2023)
        assert all(set(params) == {"DATABASE_ID", "INDICATOR", "REF_AREA"} for params in data_calls(gw.upstream))
    assert [(p["year"], p["value"]) for p in env.data["series"]] == [(2022, 29.405899), (2023, 32.0704)]
    assert [p["year"] for p in only_start.data["series"]] == [2023, 2024]


async def test_series_accepts_the_datahub_code_and_says_which_code_the_data_belongs_to(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    async with gateway(tmp_path, monkeypatch, mode="data360") as gw:
        env = await gw.call("get_country_indicator_series", country="morocco", indicator_code="11624", start_year=2024)
    assert env.data["indicator"]["code"] == "IT_NET_USER" and env.data["indicator"]["requested_code"] == "11624"
    assert env.data["series"][0]["anchor"] == "IT_NET_USER:MAR:2024" and env.data["series"][0]["value"] == 91.2


async def test_series_in_several_units_returns_the_per_100_unit_and_names_the_other(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    async with gateway(tmp_path, monkeypatch, mode="data360") as gw:
        env = await gw.call("get_country_indicator_series", country="KE", indicator_code="IT_CEL_SETS", start_year=2024)
    assert env.data["series"] == [{
        "year": 2024, "value": 126.477706, "unit": "Subscriptions per 100 inhabitants", "note": None, "anchor": "IT_CEL_SETS:KEN:2024",
    }]
    assert env.data["indicator"]["unit"] == "Subscriptions per 100 inhabitants"
    assert env.notices[-1] == (
        "IT_CEL_SETS is also published in other units (Subscriptions). Values here are in: Subscriptions per 100 inhabitants."
    )


@pytest.mark.parametrize(
    ("spelling", "iso3"),
    [
        ("Kenya", "KEN"), ("ke", "KEN"), ("KEN", "KEN"), ("Morocco", "MAR"), ("MA", "MAR"),
        ("South Korea", "KOR"), ("Korea (Rep. of)", "KOR"), ("Côte d'Ivoire", "CIV"), ("Ivory Coast", "CIV"),
        ("United States of America", "USA"), ("UK", "GBR"), ("Türkiye", "TUR"), ("Viet Nam", "VNM"),
        ("Iran (Islamic Republic of)", "IRN"), ("DR Congo", "COD"), ("Russia", "RUS"),
    ],
)
async def test_country_is_normalized_to_alpha3_in_the_request_and_in_the_result(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, spelling: str, iso3: str):
    async with gateway(tmp_path, monkeypatch, mode="data360") as gw:
        env = await gw.call("get_country_indicator_series", country=spelling, indicator_code="IT_NET_USER", start_year=2024)
        assert data_calls(gw.upstream)[0]["REF_AREA"] == iso3
    assert env.error is None and env.data["country"]["iso3"] == iso3
    assert all(point["anchor"].split(":")[1] == iso3 for point in env.data["series"])


async def test_series_for_a_country_without_observations_is_an_explicit_not_found(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    async with gateway(tmp_path, monkeypatch, mode="data360") as gw:
        env = await gw.call("get_country_indicator_series", country="France", indicator_code="MOB_COV_5G")
    assert env.error is None and env.data["series"] == [] and env.total_available == 0
    assert env.provenance.verification_status == "NOT_FOUND"
    assert env.data["message"] == "The indicator MOB_COV_5G exists, but the source publishes no observation of it for France (FRA)."


async def test_series_outside_the_published_years_says_which_years_exist(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    async with gateway(tmp_path, monkeypatch, mode="data360") as gw:
        env = await gw.call("get_country_indicator_series", country="Morocco", indicator_code="MOB_COV_5G", start_year=2024)
    assert env.data["series"] == [] and env.provenance.verification_status == "NOT_FOUND"
    assert "no observation for Morocco (MAR) from 2024 to the latest year" in env.data["message"]
    assert env.data["message"].endswith("to 2023.")


@pytest.mark.parametrize(("code", "candidates"), [("NOPE_X", 0), ("99999", 0), ("242", 3), ("100095", 4)])
async def test_unknown_or_ambiguous_indicator_is_not_found_with_a_hint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, code: str, candidates: int):
    async with gateway(tmp_path, monkeypatch, mode="data360") as gw:
        env = await gw.call("get_country_indicator_series", country="Kenya", indicator_code=code)
        assert data_calls(gw.upstream) == []
    assert env.error is None and env.total_available == 0
    assert env.provenance.verification_status == "NOT_FOUND"
    assert env.data["hint"] == "Call search_ict_indicators to find a valid indicator code."
    assert len(env.data["candidates"]) == candidates
    assert env.data["corpus_boundary"]["indicators_available"] == 39


@pytest.mark.parametrize(
    ("arguments", "fragment"),
    [
        ({"country": "Kenia", "indicator_code": "IT_NET_USER"}, "Kenya (KEN)"),
        ({"country": "Korea", "indicator_code": "IT_NET_USER"}, "KOR"),
        ({"country": "Atlantis", "indicator_code": "IT_NET_USER"}, "alpha-3"),
        ({"country": "Kenya", "indicator_code": "IT_NET_USER", "start_year": 2024, "end_year": 2020}, "Swap"),
        ({"country": "Kenya", "indicator_code": "IT NET USER"}, None),
        ({"country": "Kenya", "indicator_code": "x'; DROP TABLE api_cache; --"}, None),
        ({"country": "Kenya", "indicator_code": "https://example.com/x"}, None),
        ({"country": "Kenya", "indicator_code": "IT_NET_USER", "start_year": 1800}, None),
        ({"country": "K", "indicator_code": "IT_NET_USER"}, None),
        ({"indicator_code": "IT_NET_USER"}, None),
    ],
)
async def test_series_rejects_invalid_arguments_without_calling_upstream(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, arguments: dict, fragment: str | None):
    async with gateway(tmp_path, monkeypatch, mode="data360") as gw:
        env = await gw.call("get_country_indicator_series", **arguments)
        assert gw.upstream.calls == []
    assert env.error.code == "VALIDATION_ERROR" and env.data is None
    if fragment:
        assert fragment in (env.error.hint or "")


# --------------------------------------------------------------------------------------
# compare_countries_connectivity (REQ-FN-103)
# --------------------------------------------------------------------------------------


async def test_compare_flags_the_recorded_year_mismatch_and_never_aligns_values(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Recorded on 2026-12-29: MOB_COV_5G ends in 2024 for Kenya and in 2023 for Morocco."""
    async with gateway(tmp_path, monkeypatch, mode="data360") as gw:
        env = await gw.call("compare_countries_connectivity", countries=["Kenya", "MA"], indicator_codes=["MOB_COV_5G", "IT_NET_USER"])
        assert data_calls(gw.upstream) == [{"DATABASE_ID": "ITU_DH", "INDICATOR": "IT_NET_USER,MOB_COV_5G", "REF_AREA": "KEN,MAR"}]
    assert env.data["countries"] == [{"iso3": "KEN", "name": "Kenya"}, {"iso3": "MAR", "name": "Morocco"}]
    coverage, users = env.data["comparisons"]
    assert coverage["indicator"]["code"] == "MOB_COV_5G" and coverage["found"]
    assert [(r["iso3"], r["year"], r["value"], r["missing"]) for r in coverage["rows"]] == [
        ("KEN", 2024, 14.0, False), ("MAR", 2023, 0.0, False),
    ]
    assert coverage["rows"][0]["anchor"] == "MOB_COV_5G:KEN:2024" and coverage["rows"][0]["unit"] == "Percentage of population"
    assert coverage["year_mismatch"] is True and coverage["missing"] == []
    assert coverage["latest_common_year"] == 2023
    assert coverage["latest_common_values"] == [
        {"iso3": "KEN", "value": 1.2, "anchor": "MOB_COV_5G:KEN:2023"}, {"iso3": "MAR", "value": 0.0, "anchor": "MOB_COV_5G:MAR:2023"},
    ]
    assert (
        "MOB_COV_5G: the latest years differ (KEN 2024, MAR 2023), so the latest values are not for the same year. "
        "The latest year all of them report is 2023."
    ) in env.notices

    assert users["year_mismatch"] is False and users["latest_common_year"] == 2024
    assert [(r["iso3"], r["year"], r["value"]) for r in users["rows"]] == [("KEN", 2024, 34.976225), ("MAR", 2024, 91.2)]
    assert not any(notice.startswith("IT_NET_USER: the latest years differ") for notice in env.notices)
    assert env.total_available == 2 and env.provenance.verification_status == "VERIFIED_EXACT"
    assert {"MOB_COV_5G:KEN:2024", "MOB_COV_5G:MAR:2023", "IT_NET_USER:MAR:2024"} <= set(env.provenance.exact_anchors)


async def test_compare_reports_missing_countries_and_unknown_indicators(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    async with gateway(tmp_path, monkeypatch, mode="data360") as gw:
        env = await gw.call(
            "compare_countries_connectivity", countries=["KEN", "France", "MAR"], indicator_codes=["MOB_COV_4G", "NOPE_X", "242"]
        )
    coverage, unknown, ambiguous = env.data["comparisons"]
    assert coverage["missing"] == ["FRA"]
    assert coverage["rows"][1] == {
        "iso3": "FRA", "name": "France", "year": None, "value": None, "unit": None, "anchor": None, "missing": True,
    }
    assert "MOB_COV_4G: no observation for FRA." in env.notices
    assert unknown["found"] is False and "search_ict_indicators" in unknown["message"] and unknown["rows"] == []
    assert ambiguous["found"] is False and "INT_BAND_PER_USR, INT_BAND_PER_PS, INT_CONN_BAND" in ambiguous["message"]
    assert env.provenance.verification_status == "PARTIAL_MATCH"


async def test_compare_tells_a_country_published_only_by_breakdown_from_one_without_data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Seen live with ICT_SKLS_COM_CB for Brazil: rows exist, but only per skill level, so there is no total to compare."""
    upstream = FakeUpstream()
    template = next(row for row in upstream.data360.rows if row["INDICATOR"] == "MOB_COV_4G" and row["REF_AREA"] == "KEN")
    for level in ("BASIC", "ABOVE_BASIC"):
        upstream.data360.rows.append({**template, "REF_AREA": "FRA", "COMP_BREAKDOWN_1": level, "TIME_PERIOD": "2023"})
    async with gateway(tmp_path, monkeypatch, mode="data360", upstream=upstream) as gw:
        env = await gw.call("compare_countries_connectivity", countries=["KEN", "France", "Spain"], indicator_codes=["MOB_COV_4G"])
    (coverage,) = env.data["comparisons"]
    assert coverage["missing"] == ["FRA", "ESP"]
    assert [row["value"] for row in coverage["rows"][1:]] == [None, None]  # a breakdown value never stands in for a total
    assert "MOB_COV_4G: no observation for ESP." in env.notices
    assert (
        "MOB_COV_4G: FRA is published only by breakdown (COMP_BREAKDOWN_1=ABOVE_BASIC, COMP_BREAKDOWN_1=BASIC), "
        "with no total series. This tool compares total series only."
    ) in env.notices
    assert not any("no observation for FRA" in notice for notice in env.notices)


async def test_compare_with_no_known_indicator_is_not_found_and_fetches_no_data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    async with gateway(tmp_path, monkeypatch, mode="data360") as gw:
        env = await gw.call("compare_countries_connectivity", countries=["KEN", "MAR"], indicator_codes=["NOPE_X"])
        assert data_calls(gw.upstream) == []
    assert env.error is None and env.provenance.verification_status == "NOT_FOUND"


async def test_compare_deduplicates_countries_and_indicators(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    async with gateway(tmp_path, monkeypatch, mode="data360") as gw:
        env = await gw.call(
            "compare_countries_connectivity", countries=["Kenya", "KE", "Morocco"], indicator_codes=["MOB_COV_5G", "MOB_COV_5G"]
        )
    assert [c["iso3"] for c in env.data["countries"]] == ["KEN", "MAR"]
    assert len(env.data["comparisons"]) == 1


@pytest.mark.parametrize(
    "arguments",
    [
        {"countries": ["Kenya"], "indicator_codes": ["MOB_COV_5G"]},
        {"countries": ["Kenya", "KE", "KEN"], "indicator_codes": ["MOB_COV_5G"]},
        {"countries": ["KEN", "MAR", "FRA", "DEU", "ESP", "ITA", "PRT"], "indicator_codes": ["MOB_COV_5G"]},
        {"countries": ["KEN", "MAR"], "indicator_codes": []},
        {"countries": ["KEN", "MAR"], "indicator_codes": ["A", "B", "C", "D", "E", "F"]},
        {"countries": ["KEN", "Atlantis"], "indicator_codes": ["MOB_COV_5G"]},
        {"countries": "KEN,MAR", "indicator_codes": ["MOB_COV_5G"]},
    ],
)
async def test_compare_rejects_invalid_arguments_without_calling_upstream(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, arguments: dict):
    async with gateway(tmp_path, monkeypatch, mode="data360") as gw:
        env = await gw.call("compare_countries_connectivity", **arguments)
        assert gw.upstream.calls == []
    assert env.error.code == "VALIDATION_ERROR"


async def test_largest_comparison_fits_in_16_kb(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """6 countries x 5 indicators, every cell filled: the Kenya rows are copied to four more countries."""
    upstream = FakeUpstream()
    kenya = [row for row in upstream.data360.rows if row["REF_AREA"] == "KEN"]
    for iso3 in ("FRA", "DEU", "ESP", "ITA"):
        upstream.data360.rows.extend({**row, "REF_AREA": iso3} for row in kenya)
    async with gateway(tmp_path, monkeypatch, mode="data360", upstream=upstream) as gw:
        env = await gw.call(
            "compare_countries_connectivity",
            countries=["Kenya", "Morocco", "France", "Germany", "Spain", "Italy"],
            indicator_codes=["IT_NET_USER", "MOB_COV_4G", "ACT_MOB_SB", "IT_NET_BBND", "IT_CEL_SETS"],
        )
    assert env.error is None and env.truncated is False
    assert sum(len(c["rows"]) for c in env.data["comparisons"]) == 30
    assert not any(row["missing"] for c in env.data["comparisons"] for row in c["rows"])
    assert serialized_size(env.model_dump(mode="json")) <= 16 * 1024


# --------------------------------------------------------------------------------------
# get_indicator_methodology (REQ-FN-104)
# --------------------------------------------------------------------------------------


async def test_methodology_returns_definition_unit_scope_caveats_and_licence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    async with gateway(tmp_path, monkeypatch, mode="data360") as gw:
        env = await gw.call("get_indicator_methodology", indicator_code="mob_cov_4g")
    data = env.data
    assert (data["code"], data["anchor"], data["name"]) == ("MOB_COV_4G", "MOB_COV_4G", "Population coverage, at least 4G")
    assert data["definition"].startswith("Percentage of inhabitants that are within range of at least a 4G/ LTE mobile-cellular signal")
    assert data["unit"] == "Percentage of population"
    assert data["scope"]["periodicity"] == "Annual" and data["scope"]["years"] == {"start": 2012, "end": 2024}
    assert data["methodology"].startswith("The data are collected directly from governments")
    assert data["caveats"][0].startswith("Limitation: ")
    assert data["licence"] == {"name": "CC BY-NC-SA 3.0 IGO", "url": "https://creativecommons.org/licenses/by-nc-sa/3.0/igo/"}
    assert data["source"] == {
        "organization": "International Telecommunication Union (ITU)", "url": "https://datahub.itu.int/data/?i=100095&s=19306",
    }
    assert data["version_date"] == "2026-04-03"
    assert (env.total_available, env.provenance.verification_status) == (1, "VERIFIED_EXACT")
    assert env.provenance.exact_anchors[0] == "MOB_COV_4G" and env.notices == [MIRROR_NOTICE]


async def test_methodology_of_an_unknown_indicator_is_not_found(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    async with gateway(tmp_path, monkeypatch, mode="data360") as gw:
        env = await gw.call("get_indicator_methodology", indicator_code="NOPE_X")
    assert env.error is None and env.provenance.verification_status == "NOT_FOUND"
    assert env.data["message"] == "'NOPE_X' is not an indicator code of World Bank Data360 (ITU DataHub dataset)."
    assert env.data["hint"] == "Call search_ict_indicators to find a valid indicator code."


# --------------------------------------------------------------------------------------
# The same tools on the ITU DataHub. CONTRACT UNVERIFIED FROM THE BUILD MACHINE.
# --------------------------------------------------------------------------------------


async def test_datahub_contract_unverified_tools_work_on_the_described_api(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Contract unverified from the build machine: payloads follow a third party's description of the ITU API."""
    async with gateway(tmp_path, monkeypatch, mode="datahub", upstream=FakeUpstream(datahub="contract")) as gw:
        found = await gw.call("search_ict_indicators", query="internet")
        series = await gw.call("get_country_indicator_series", country="Kenya", indicator_code="IT_NET_USER", start_year=2023)
        compared = await gw.call("compare_countries_connectivity", countries=["Kenya", "Morocco"], indicator_codes=["MOB_COV_5G"])
        method = await gw.call("get_indicator_methodology", indicator_code="11624")
        assert gw.upstream.calls_to(DATA360_HOST) == []
        assert {call.host for call in gw.upstream.calls} == {DATAHUB_HOST}

    assert [ind["indicator_code"] for ind in found.data["indicators"]] == ["11624"]
    assert found.data["indicators"][0]["other_codes"] == ["IT_NET_USER"]
    assert series.data["indicator"] == {
        "code": "11624", "name": "Individuals using the Internet", "unit": "%",
        "source_url": "https://datahub.itu.int/data/?i=11624", "requested_code": "IT_NET_USER",
    }
    assert [(p["year"], p["value"], p["anchor"]) for p in series.data["series"]] == [
        (2023, 32.0704, "11624:KEN:2023"), (2024, 34.976225, "11624:KEN:2024"),
    ]
    block = compared.data["comparisons"][0]
    assert block["year_mismatch"] is True and block["indicator"]["requested_code"] == "MOB_COV_5G"
    assert [(r["iso3"], r["year"], r["value"]) for r in block["rows"]] == [("KEN", 2024, 14.0), ("MAR", 2023, 0.0)]
    assert method.data["definition"].startswith("Proportion of individuals who used the Internet")
    assert method.data["licence"] is None
    for env in (found, series, compared, method):
        assert env.provenance.source_system == "ITU_DATAHUB_V2"
        assert any("ITU publishes no documentation for this API" in notice for notice in env.notices)
