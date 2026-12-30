"""Fake upstream servers for the Suite A tests, built from the recorded fixtures. No network.

`FakeUpstream` is an `httpx.MockTransport` handler that answers for the three upstream hosts:

* data360api.worldbank.org: the recorded catalog and metadata documents, and `/data360/data`
  answers assembled from the recorded Kenya and Morocco rows (with the real 1000-row paging rule);
* api.datahub.itu.int: the recorded HTTP 403 by default, or payloads shaped like the third-party
  contract (`datahub="contract"`; CONTRACT UNVERIFIED FROM THE BUILD MACHINE);
* datatracker.ietf.org: the recorded statements, events and groups behind the filter rules the
  real API was observed to apply, including join duplicates.

`gateway()` wires a private MCP server that has only Suite A registered to a temporary runtime.db
and to the fake, and connects an in-memory MCP client to it.

The tests at the bottom check the fakes against recorded answers.
"""

from __future__ import annotations

import json
import re
from collections.abc import AsyncIterator, Iterable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

import httpx
import pytest
from mcp import Client

from mcp_server.governance import AuditLog, Envelope, GovernedMCPServer
from mcp_server.runtime import Runtime, set_runtime
from mcp_server.suites import live_data
from mcp_server.upstream.http import (
    DATA360_HOST,
    DATAHUB_HOST,
    DATATRACKER_HOST,
    UpstreamClient,
    allowed_hosts,
)
from mcp_server.upstream.services import HTTP_CLIENT_KEY, ICT_SOURCE_ENV
from one_itu_common.config import Settings, load_settings

FIXTURES = Path(__file__).resolve().parent / "fixtures"
D360 = FIXTURES / "datahub" / "worldbank_data360"
DT = FIXTURES / "datatracker"

FailureMode = Literal["http_500", "http_503", "forbidden", "timeout", "connect", "plain_text", "html"]


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


@dataclass(frozen=True)
class Call:
    method: str
    host: str
    path: str
    params: dict[str, str]
    body: dict[str, Any] | None


def _json(payload: Any, status: int = 200, content_type: str = "application/json") -> httpx.Response:
    return httpx.Response(status, content=json.dumps(payload).encode(), headers={"content-type": content_type})


# --------------------------------------------------------------------------------------
# World Bank Data360
# --------------------------------------------------------------------------------------

_FULL_SERIES_FILES = (
    "series_IT_NET_USER_KEN_all_disaggregations", "series_IT_NET_USER_MAR_totals",
    "series_IT_CEL_SETS_KEN", "series_IT_CEL_SETS_MAR", "series_ACT_MOB_SB_KEN", "series_ACT_MOB_SB_MAR",
    "series_IT_NET_BBND_KEN", "series_IT_NET_BBND_MAR", "series_MOB_COV_4G_KEN", "series_MOB_COV_4G_MAR",
    "series_MOB_COV_5G_KEN", "series_MOB_COV_5G_MAR",
)


class FakeData360:
    def __init__(self) -> None:
        self.catalog = load(D360 / "catalog_itu_dh_gateway_query.json")
        self.rows: list[dict[str, Any]] = []
        for name in _FULL_SERIES_FILES:
            recording = load(D360 / f"{name}.json")
            assert "_trimmed" not in recording, name
            self.rows.extend(recording["body_json"]["value"])
        self.page_size = 1000

    def handle(self, call: Call) -> httpx.Response:
        if call.method == "POST" and call.path == "/data360/metadata":
            return self._metadata(call.body or {})
        if call.method == "GET" and call.path == "/data360/data":
            return self._data(call.params)
        return httpx.Response(404)  # recorded: unknown path gives 404 with an empty body

    def _metadata(self, body: dict[str, Any]) -> httpx.Response:
        query = body.get("query", "")
        if query == self.catalog["request"]["json_body"]["query"]:
            return _json(self.catalog["body_json"])
        match = re.search(r"series_description/idno eq '([A-Za-z0-9_]+)'", query)
        path = D360 / f"metadata_{match.group(1)}.json" if match else None
        if path is not None and path.is_file():
            return _json(load(path)["body_json"])
        return _json(load(D360 / "error_metadata_unknown_indicator_200_empty.json")["body_json"])

    def _data(self, params: dict[str, str]) -> httpx.Response:
        if set(params) - {"DATABASE_ID", "INDICATOR", "REF_AREA", "skip"}:
            return _json({"fake": "parameter the gateway is not expected to send"}, 400)
        if params.get("DATABASE_ID") != "ITU_DH":
            recording = load(D360 / "error_unknown_database_417.json")
            return _json(recording["body_json"], recording["status"], recording["content_type"])
        indicators, areas = params["INDICATOR"].split(","), params["REF_AREA"].upper().split(",")
        rows = [row for row in self.rows if row["INDICATOR"] in indicators and row["REF_AREA"] in areas]
        skip = int(params.get("skip", "0"))
        return _json({"count": len(rows), "value": rows[skip : skip + self.page_size]})


# --------------------------------------------------------------------------------------
# ITU DataHub: recorded 403, or the third-party contract (unverified)
# --------------------------------------------------------------------------------------

_DATAHUB_UNKNOWN_ID = "Cannot set properties of undefined (setting 'availableCountries')"


def _datahub_record(code_id: int, short_code: str, iso3: str, name: str, year: int, value: str, source: str) -> dict[str, Any]:
    """One `DataPoint` in the shape of the contract's `internetUsersUSA` example."""
    data_id = code_id * 10000 + year
    return {
        "codeID": code_id, "shortName": name, "answer": [{"value": value, "id": data_id}], "dataID": data_id,
        "code": short_code, "isoCode": iso3, "dataNote": "", "dataYear": year, "countryID": 0, "dataSource": source,
    }


class FakeDataHub:
    """`forbidden`: every path answers the recorded 403. `contract`: payloads shaped like the third-party
    description. The first USA record is that description's own example; the Kenya and Morocco values
    are the ITU values recorded from Data360, put into the described record shape. Out of year order
    on purpose."""

    def __init__(self, mode: Literal["forbidden", "contract"]) -> None:
        self.mode = mode
        self.forbidden = load(FIXTURES / "datahub" / "itu_live" / "api_403_data_bycode_11624_byiso_KEN.json")
        contract = load(FIXTURES / "datahub" / "itu_third_party_unverified" / "apisio_observed_contract_2026-07.json")
        by_path = {op["path"]: op for op in contract["operations"]}
        usa = by_path["/data/bycode/{codeID}/byiso/{iso}"]["responses"]["200"]["examples"]["internetUsersUSA"]
        self.series = {
            ("11624", "USA"): usa,
            ("11624", "KEN"): [
                _datahub_record(11624, "i99H", "KEN", "Kenya", 2024, "34.976225", "ITU estimate."),
                _datahub_record(11624, "i99H", "KEN", "Kenya", 2022, "29.405899", "Communications Authority of Kenya."),
                _datahub_record(11624, "i99H", "KEN", "Kenya", 2023, "32.0704", "ITU estimate."),
            ],
            ("11624", "MAR"): [_datahub_record(11624, "i99H", "MAR", "Morocco", 2024, "91.2", "ANRT.")],
            ("34236", "KEN"): [_datahub_record(34236, "i271G5", "KEN", "Kenya", 2024, "14", "")],
            ("34236", "MAR"): [_datahub_record(34236, "i271G5", "MAR", "Morocco", 2023, "0", "")],
        }
        self.categories = [
            {
                "category": "Connectivity", "categorySort": 1,
                "subCategory": [
                    {
                        "subCategory": "Internet use", "subCategorySort": 1,
                        "items": [
                            {"codeID": 11624, "label": "Individuals using the Internet", "databaseID": 1,
                             "seriesType": "Single", "indicatorSort": 1, "external": False, "isCollection": False},
                        ],
                    },
                    {
                        "subCategory": "Mobile network coverage", "subCategorySort": 2,
                        "items": [
                            {"codeID": 34236, "label": "Population covered by at least a 5G mobile network", "databaseID": 1,
                             "seriesType": "Single", "indicatorSort": 2, "external": False, "isCollection": False},
                            {"codeID": "not-a-number", "label": "Malformed item that must be skipped"},
                        ],
                    },
                ],
            }
        ]
        self.definitions = {
            "11624": {
                "codeID": 11624, "code": "i99H", "label": "Individuals using the Internet",
                "codeDesc": "Proportion of individuals who used the Internet from any location in the last three months.",
                "units": "%", "unitsType": "Percentage", "answerType": "Number", "startYear": 2000, "endYear": 2024,
                "category": "Connectivity", "subCategory": "Internet use", "seriesType": "Single",
                "availableCountries": [{"isoCode": "KEN"}, {"isoCode": "MAR"}, {"isoCode": "USA"}],
                "sibling": [], "disaggregation": [{"label": "Sex"}, {"label": "Age"}],
                "landingPage": "https://datahub.itu.int/data/?i=11624",
                "Question": "Percentage of individuals using the Internet", "Comment": "",
            },
            "34236": {
                "codeID": 34236, "code": "i271G5", "label": "Population covered by at least a 5G mobile network",
                "units": "%", "startYear": 2018, "endYear": 2024, "availableCountries": [], "disaggregation": None,
            },
        }

    def handle(self, call: Call) -> httpx.Response:
        if self.mode == "forbidden":
            return _json(self.forbidden["body_json"], self.forbidden["status"], self.forbidden["content_type"])
        if call.path == "/v2/dictionaries/getcategories":
            return _json(self.categories)
        if match := re.fullmatch(r"/v2/dictionaries/getbyid/(\d+)", call.path):
            if match.group(1) in self.definitions:
                return _json([self.definitions[match.group(1)]])
            # Described behaviour: HTTP 500, plain-text JavaScript error, JSON content type.
            return httpx.Response(500, content=_DATAHUB_UNKNOWN_ID.encode(), headers={"content-type": "application/json"})
        if match := re.fullmatch(r"/v2/data/bycode/(\d+)/byiso/([A-Z]{3})", call.path):
            return _json(self.series.get((match.group(1), match.group(2)), []))
        return _json(self.forbidden["body_json"], 403)


# --------------------------------------------------------------------------------------
# IETF Datatracker
# --------------------------------------------------------------------------------------

_STATEMENT_FILES = (
    "example_a_liaisons_from_sg13", "example_b_liaisons_from_itu_r", "example_b_liaisons_to_itu_r",
    "example_c_imt_5g_action_from_itu", "duplicates_to_itu",
)
_EVENT_FILES = ("example_a_posted_events", "example_b_posted_events", "example_c_posted_events", "posted_events_2291_2294_2296")
_GROUP_FILES = ("groups_itu_catalogue", "example_a_groups", "example_b_groups", "example_c_groups", "groups_83_2652")

_STATEMENT_PARAMS = {
    "from_groups__in", "to_groups__in", "id__in", "state", "purpose", "purpose__in",
    "title__icontains", "title__iregex", "order_by", "limit", "offset",
}
_EVENT_PARAMS = {
    "type", "statement__in", "statement__state", "statement__from_groups__in", "statement__to_groups__in",
    "statement__purpose", "statement__purpose__in", "time__gte", "time__lt", "limit", "offset",
}
_GROUP_PARAMS = {"acronym__istartswith", "id__in", "limit", "offset"}


def _tail(uri: str) -> str:
    return uri.rstrip("/").rsplit("/", 1)[-1]


def _ids(value: str) -> set[int]:
    return {int(part) for part in value.split(",") if part}


class FakeDatatracker:
    def __init__(self) -> None:
        self.statements: dict[int, dict[str, Any]] = {}
        for name in _STATEMENT_FILES:
            for obj in load(DT / f"{name}.json")["objects"]:
                self.statements[obj["id"]] = obj
        detail = load(DT / "liaison_detail_2291.json")
        self.statements[detail["id"]] = detail
        self.events = [obj for name in _EVENT_FILES for obj in load(DT / f"{name}.json")["objects"]]
        self.groups: dict[int, dict[str, Any]] = {}
        for name in _GROUP_FILES:
            for obj in load(DT / f"{name}.json")["objects"]:
                self.groups[obj["id"]] = obj

    def handle(self, call: Call) -> httpx.Response:
        routes = {
            "/api/v1/liaisons/liaisonstatement/": (self._statements, _STATEMENT_PARAMS),
            "/api/v1/liaisons/liaisonstatementevent/": (self._events, _EVENT_PARAMS),
            "/api/v1/group/group/": (self._groups, _GROUP_PARAMS),
        }
        if call.path not in routes:
            return httpx.Response(404, content=b"<!DOCTYPE html><html>", headers={"content-type": "text/html; charset=utf-8"})
        rows_for, known = routes[call.path]
        if set(call.params) - known:
            # The real API ignores unknown filters and returns everything. The fake refuses them, so a
            # typo in the gateway fails a test instead of passing with unfiltered data.
            return _json({"error": f"fake: unexpected filter {sorted(set(call.params) - known)}"}, 400)
        return self._page(call, rows_for(call.params))

    @staticmethod
    def _page(call: Call, rows: list[dict[str, Any]]) -> httpx.Response:
        limit, offset = int(call.params.get("limit", "20")), int(call.params.get("offset", "0"))
        more = offset + limit < len(rows)
        meta = {
            "limit": limit, "offset": offset, "previous": None, "total_count": len(rows),
            "next": f"{call.path}?limit={limit}&offset={offset + limit}" if more else None,
        }
        return _json({"meta": meta, "objects": rows[offset : offset + limit]})

    def _matches(self, statement: dict[str, Any], params: dict[str, str], prefix: str) -> int:
        """Number of join rows a statement produces under the filters (0 = filtered out)."""
        if f"{prefix}state" in params and _tail(statement["state"]) != params[f"{prefix}state"]:
            return 0
        purpose = _tail(statement["purpose"])
        if f"{prefix}purpose" in params and purpose != params[f"{prefix}purpose"]:
            return 0
        if f"{prefix}purpose__in" in params and purpose not in params[f"{prefix}purpose__in"].split(","):
            return 0
        rows = 1
        for key in ("from_groups", "to_groups"):
            if f"{prefix}{key}__in" in params:
                wanted = _ids(params[f"{prefix}{key}__in"])
                rows *= sum(int(_tail(uri)) in wanted for uri in statement[key])  # one row per matching group
        return rows

    def _statements(self, params: dict[str, str]) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for statement in self.statements.values():
            if "id__in" in params and statement["id"] not in _ids(params["id__in"]):
                continue
            if "title__icontains" in params and params["title__icontains"].casefold() not in statement["title"].casefold():
                continue
            if "title__iregex" in params and not re.search(params["title__iregex"], statement["title"], re.IGNORECASE):
                continue
            rows.extend([statement] * self._matches(statement, params, ""))
        return sorted(rows, key=lambda s: s["id"], reverse=params.get("order_by") == "-id")

    def _events(self, params: dict[str, str]) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for event in self.events:
            statement_id = int(_tail(event["statement"]))
            if "type" in params and _tail(event["type"]) != params["type"]:
                continue
            if "statement__in" in params and statement_id not in _ids(params["statement__in"]):
                continue
            if "time__gte" in params and event["time"] < params["time__gte"]:
                continue
            if "time__lt" in params and event["time"] >= params["time__lt"]:
                continue
            statement = self.statements.get(statement_id)
            needs_statement = any(key.startswith("statement__") and key != "statement__in" for key in params)
            if statement is None and needs_statement:
                continue
            rows.extend([event] * (self._matches(statement, params, "statement__") if statement else 1))
        return sorted(rows, key=lambda e: e["time"], reverse=True)  # observed default order: newest first

    def _groups(self, params: dict[str, str]) -> list[dict[str, Any]]:
        groups: Iterable[dict[str, Any]] = self.groups.values()
        if "acronym__istartswith" in params:
            groups = [g for g in groups if g["acronym"].lower().startswith(params["acronym__istartswith"].lower())]
        if "id__in" in params:
            groups = [g for g in groups if g["id"] in _ids(params["id__in"])]
        return sorted(groups, key=lambda g: g["id"])


# --------------------------------------------------------------------------------------
# The transport handler
# --------------------------------------------------------------------------------------


@dataclass
class FakeUpstream:
    datahub: Literal["forbidden", "contract"] = "forbidden"
    calls: list[Call] = field(default_factory=list)
    fail: dict[str, FailureMode] = field(default_factory=dict)  # host -> simulated failure

    def __post_init__(self) -> None:
        self.data360 = FakeData360()
        self.itu = FakeDataHub(self.datahub)
        self.datatracker = FakeDatatracker()

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else None
        call = Call(request.method, request.url.host, request.url.path, dict(request.url.params), body)
        self.calls.append(call)
        if (mode := self.fail.get(call.host)) is not None:
            return _failure(mode, request)
        handlers = {DATA360_HOST: self.data360.handle, DATAHUB_HOST: self.itu.handle, DATATRACKER_HOST: self.datatracker.handle}
        return handlers[call.host](call)

    def calls_to(self, host: str) -> list[Call]:
        return [call for call in self.calls if call.host == host]


def _failure(mode: FailureMode, request: httpx.Request) -> httpx.Response:
    if mode == "timeout":
        raise httpx.ReadTimeout("simulated timeout", request=request)
    if mode == "connect":
        raise httpx.ConnectError("simulated connection failure", request=request)
    if mode == "forbidden":
        return _json({"message": "Forbidden"}, 403)
    if mode == "plain_text":  # HTTP 200 whose body is an error string, with a JSON content type
        return httpx.Response(200, content=b"Traceback: secret /srv/app/handler.js line 42", headers={"content-type": "application/json"})
    if mode == "html":
        return httpx.Response(200, content=b"<!DOCTYPE html><html><body>maintenance</body></html>", headers={"content-type": "text/html"})
    return httpx.Response(int(mode.removeprefix("http_")), content=b"TypeError: secret stack trace at /srv/app/handler.js:42")


# --------------------------------------------------------------------------------------
# Gateway under test
# --------------------------------------------------------------------------------------


@dataclass
class Gateway:
    client: Client
    upstream: FakeUpstream | None  # None in the live tests, which use the real transport
    runtime: Runtime

    async def call(self, tool: str, **arguments: Any) -> Envelope:
        result = await self.client.call_tool(tool, arguments)
        env = Envelope.model_validate(result.structured_content)
        assert result.is_error is (env.error is not None)
        return env

    def expire_cache(self, age: timedelta = timedelta(minutes=1)) -> None:
        """Make every cached answer look as if its TTL ran out `age` ago."""
        stamp = (datetime.now(UTC) - age).strftime("%Y-%m-%dT%H:%M:%SZ")
        assert self.runtime.runtime_db is not None
        self.runtime.runtime_db.execute("UPDATE api_cache SET expires_at_utc = ?", (stamp,))

    def cache_rows(self) -> int:
        assert self.runtime.runtime_db is not None
        return self.runtime.runtime_db.query_one("SELECT count(*) FROM api_cache")[0]


def settings_for(tmp_path: Path) -> Settings:
    return replace(load_settings(), runtime_db=tmp_path / "runtime.db")


@asynccontextmanager
async def gateway(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    mode: str = "auto",
    upstream: FakeUpstream | None = None,
) -> AsyncIterator[Gateway]:
    """A private MCP server with only Suite A, a temporary runtime.db and the fake upstream."""
    upstream = upstream or FakeUpstream()
    monkeypatch.setenv(ICT_SOURCE_ENV, mode)
    settings = settings_for(tmp_path)
    runtime = Runtime(settings)
    set_runtime(runtime)
    http = UpstreamClient(settings, allowed_hosts(mode), transport=httpx.MockTransport(upstream), retry_delay_s=0)
    runtime.cache[HTTP_CLIENT_KEY] = http
    server = GovernedMCPServer(
        "suite-a-under-test", version="0", log_level="ERROR", subscriptions=False,
        audit=AuditLog(runtime.runtime_db, "test-salt", 90), max_payload_bytes=settings.max_payload_bytes,
    )
    live_data.register(server)
    try:
        async with Client(server) as client:
            yield Gateway(client, upstream, runtime)
    finally:
        await http.aclose()
        await runtime.aclose()
        set_runtime(None)


# --------------------------------------------------------------------------------------
# The fakes agree with recorded answers
# --------------------------------------------------------------------------------------


def _get(fake: FakeUpstream, url: str) -> Any:
    return json.loads(fake(httpx.Request("GET", url)).content)


@pytest.mark.parametrize(
    "recording",
    ["example_a_liaisons_from_sg13", "example_b_liaisons_from_itu_r", "example_b_liaisons_to_itu_r", "title_all_words_imt_roadmap_from_itu"],
)
def test_fake_datatracker_returns_the_recorded_statements_for_the_recorded_request(recording: str):
    """Same request, same statements in the same order. Counts differ: the fake holds 15 statements, not 2017."""
    readme = (DT / "README.md").read_text(encoding="utf-8")
    url = re.search(rf"`{recording}\.json` \| `GET (\S+)`", readme).group(1)
    answer = _get(FakeUpstream(), url)
    assert [obj["id"] for obj in answer["objects"]] == [obj["id"] for obj in load(DT / f"{recording}.json")["objects"]]


def test_fake_datatracker_repeats_a_statement_once_per_matching_group_like_the_real_api():
    recorded = load(DT / "duplicates_to_itu.json")
    assert [obj["id"] for obj in recorded["objects"]] == [2296, 2294, 2294]  # the trap, as recorded
    catalogue = ",".join(str(g["id"]) for g in load(DT / "groups_itu_catalogue.json")["objects"])
    url = f"https://{DATATRACKER_HOST}/api/v1/liaisons/liaisonstatement/?to_groups__in={catalogue}&order_by=-id&limit=4"
    answer = _get(FakeUpstream(), url)
    assert [obj["id"] for obj in answer["objects"]] == [2296, 2294, 2294, 2294]  # 2294 goes to three ITU groups


def test_fake_data360_returns_the_recorded_rows_for_a_recorded_request():
    recorded = load(D360 / "series_MOB_COV_5G_KEN.json")
    assert _get(FakeUpstream(), recorded["request"]["url"]) == recorded["body_json"]
