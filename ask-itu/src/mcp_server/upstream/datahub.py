"""ITU DataHub API v2 provider (REQ-SW-001, REQ-FN-101..104, REQ-FN-106).

CONTRACT UNVERIFIED FROM THE BUILD MACHINE. On 2026-12-29 every request to
https://api.datahub.itu.int/v2 answered HTTP 403, and ITU publishes no API documentation. This
client follows a third party's description of the API as observed in 2026-07
(tests/fixtures/datahub/itu_third_party_unverified/). Its tests use payloads built from that
description, not recordings. Treat every field mapping below as an assumption until one request
from an unblocked host confirms it.

Endpoints used:

* `GET /dictionaries/getcategories`        indicator dictionary (category / sub-category / items)
* `GET /dictionaries/getbyid/{codeID}`     one definition: units, years, description, countries
* `GET /data/bycode/{codeID}/byiso/{ISO3}` one country series; `answer[0].value` is a string

Described failure behaviour, all handled: an unknown codeID or country is HTTP 200 with `[]`;
an unknown codeID on `getbyid` is HTTP 500 with a plain-text JavaScript error; HTTP 500 answers
have been archived with a JSON content type. The parser therefore ignores `Content-Type` and
checks every field it reads.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import anyio
from pydantic import BaseModel, TypeAdapter

from one_itu_common.config import Settings

from ..governance import SourceSystem
from .cache import ApiCache, CacheMiss, Fetched, Policy, ServedAs
from .http import DATAHUB_HOST, UpstreamClient, UpstreamError, unexpected_shape
from .ict import Indicator, Methodology, Observation
from .parsing import dicts, integer, number_or_label, text

BASE_URL = f"https://{DATAHUB_HOST}/v2"
LANDING_PAGE = "https://datahub.itu.int/data/?i={code_id}"
_MAX_CONCURRENT_REQUESTS = 4

# DataHub codeID -> Data360 indicator code, for the indicators where the Data360 metadata names
# exactly one DataHub series (read from `sources[].uri` on 2026-12-29). It lets a caller pass
# "IT_NET_USER" in `datahub` mode, where the World Bank host must not be contacted.
# tests/test_upstream_ict.py checks this table against the recorded Data360 catalog.
DATA360_CODES: dict[str, str] = {
    "15": "IT_MLT_MAIN",
    "193": "IT_CEL_SETS",
    "194": "MOB_COV_2G",
    "430": "MOB_COV_3G",
    "2653": "IT_COMP_INT_GTW",
    "2667": "IT_COMP_INT_SER",
    "8941": "IT_HH_RAD",
    "8965": "IT_HH_TV",
    "11485": "IT_INV_COMP",
    "11624": "IT_NET_USER",
    "11632": "ACT_MOB_SB",
    "12046": "IT_HH_COMP",
    "12047": "IT_HH_INT",
    "12878": "IT_COMP_BB_MOB",
    "13067": "IT_BB_FIX_TRF",
    "13068": "IT_BB_MOB_TRF",
    "19303": "IT_NET_BBND",
    "19306": "MOB_COV_4G",
    "23665": "IT_COMP_FIB",
    "34236": "MOB_COV_5G",
    "34616": "PRI_FIX_BB_5G",
    "34617": "PRI_DO_MOB",
    "34618": "PRI_LU_VD",
    "34619": "PRI_HU_VD",
    "34622": "PRI_LU_MOB",
}


class _Definition(BaseModel, frozen=True):
    """The fields of `getbyid` that the gateway uses."""

    label: str | None = None
    description: str | None = None
    units: str | None = None
    first_year: int | None = None
    last_year: int | None = None
    countries: int | None = None
    disaggregations: tuple[str, ...] = ()
    landing_page: str | None = None
    question: str | None = None
    comment: str | None = None


_INDICATORS = TypeAdapter(list[Indicator])
_OBSERVATIONS = TypeAdapter(list[Observation])
_FRESHNESS: dict[ServedAs, int] = {"CACHE_HIT": 0, "LIVE": 1, "STALE_FALLBACK": 2}


class DataHubV2Provider:
    source_system: SourceSystem = "ITU_DATAHUB_V2"
    display_name = "ITU DataHub API v2"

    def __init__(self, http: UpstreamClient, cache: ApiCache, settings: Settings) -> None:
        self._http = http
        self._cache = cache
        self._settings = settings

    def attribution(self, indicators: Sequence[Indicator]) -> list[str]:
        return [
            "Source: ITU DataHub API v2 (api.datahub.itu.int). ITU publishes no documentation for this API; "
            "the gateway reads it according to a third-party description from 2026-07."
        ]

    # ---- catalog ---------------------------------------------------------------------

    async def catalog(self, policy: Policy) -> Fetched[list[Indicator]]:
        url = f"{BASE_URL}/dictionaries/getcategories"

        async def fetch() -> list[dict[str, Any]]:
            indicators = _indicators(await self._http.get_json(url))
            if not indicators:
                raise unexpected_shape(DATAHUB_HOST)
            return [ind.model_dump(mode="json", exclude_defaults=True) for ind in indicators]

        result = await self._cache.through(
            source=self.source_system, endpoint="/dictionaries/getcategories", params={},
            ttl_s=self._settings.ttl_catalog_s, fetch=fetch, policy=policy,
        )
        return Fetched(
            _INDICATORS.validate_python(result.payload), result.status, result.fetched_utc,
            f"GET {url}", result.failure, url,
        )

    # ---- observations ----------------------------------------------------------------

    async def observations(
        self, indicators: Sequence[Indicator], iso3s: Sequence[str], policy: Policy
    ) -> Fetched[list[Observation]]:
        """One request per indicator and country: the API has no multi-country or multi-indicator call."""
        units: dict[str, str | None] = {}
        parts: list[Fetched[Any]] = []
        for indicator in indicators:  # the unit of a series is only stated in the definition
            definition = await self._definition(indicator.code, policy)
            units[indicator.code] = definition.value.units
            parts.append(definition)

        series: list[Fetched[list[Observation]]] = []
        errors: list[Exception] = []
        limiter = anyio.CapacityLimiter(_MAX_CONCURRENT_REQUESTS)

        async def load(indicator: Indicator, iso3: str) -> None:
            async with limiter:
                try:
                    series.append(await self._country_series(indicator.code, iso3, units[indicator.code], policy))
                except (UpstreamError, CacheMiss) as exc:
                    errors.append(exc)

        async with anyio.create_task_group() as tasks:
            for indicator in indicators:
                for iso3 in iso3s:
                    tasks.start_soon(load, indicator, iso3)
        if errors:
            raise errors[0]

        parts.extend(series)
        worst = max(parts, key=lambda part: _FRESHNESS[part.status])
        single = series[0].url if len(series) == 1 else None
        return Fetched(
            [obs for part in series for obs in part.value],
            worst.status,
            min(part.fetched_utc for part in series),
            f"GET {single}" if single else f"GET {BASE_URL}/data/bycode/{{codeID}}/byiso/{{ISO3}} ({len(series)} requests)",
            worst.failure,
            single,
        )

    async def _country_series(
        self, code_id: str, iso3: str, unit: str | None, policy: Policy
    ) -> Fetched[list[Observation]]:
        url = f"{BASE_URL}/data/bycode/{code_id}/byiso/{iso3}"

        async def fetch() -> list[dict[str, Any]]:
            body = await self._http.get_json(url)
            if not isinstance(body, list):
                raise unexpected_shape(DATAHUB_HOST)
            records = [rec for rec in body if isinstance(rec, dict) and rec.get("isoCode", iso3) == iso3]
            observations = [obs for rec in records if (obs := _observation(rec, code_id, iso3, unit))]
            return [obs.model_dump(mode="json", exclude_defaults=True) for obs in observations]

        result = await self._cache.through(
            source=self.source_system, endpoint="/data/bycode/byiso", params={"codeID": code_id, "iso": iso3},
            ttl_s=self._settings.ttl_series_s, fetch=fetch, policy=policy,
        )
        return Fetched(
            _OBSERVATIONS.validate_python(result.payload), result.status, result.fetched_utc,
            f"GET {url}", result.failure, url,
        )

    # ---- definition and methodology --------------------------------------------------

    async def _definition(self, code_id: str, policy: Policy) -> Fetched[_Definition]:
        url = f"{BASE_URL}/dictionaries/getbyid/{code_id}"

        async def fetch() -> dict[str, Any]:
            body = await self._http.get_json(url)
            record = body[0] if isinstance(body, list) and body else body
            if not isinstance(record, dict) or not record:
                raise unexpected_shape(DATAHUB_HOST)
            return _definition(record).model_dump(mode="json", exclude_defaults=True)

        result = await self._cache.through(
            source=self.source_system, endpoint="/dictionaries/getbyid", params={"codeID": code_id},
            ttl_s=self._settings.ttl_catalog_s, fetch=fetch, policy=policy,
        )
        return Fetched(
            _Definition.model_validate(result.payload), result.status, result.fetched_utc,
            f"GET {url}", result.failure, url,
        )

    async def methodology(self, indicator: Indicator, policy: Policy) -> Fetched[Methodology]:
        fetched = await self._definition(indicator.code, policy)
        definition = fetched.value
        methodology = Methodology(
            code=indicator.code,
            name=definition.label or indicator.name,
            definition=definition.description,
            unit=definition.units,
            first_year=definition.first_year,
            last_year=definition.last_year,
            dimensions=definition.disaggregations,
            countries_covered=definition.countries,
            methodology=definition.question,
            caveats=(definition.comment,) if definition.comment else (),
            source_organization="International Telecommunication Union (ITU)",
            source_url=definition.landing_page or LANDING_PAGE.format(code_id=indicator.code),
        )
        return Fetched(methodology, fetched.status, fetched.fetched_utc, fetched.endpoint, fetched.failure, fetched.url)


# --------------------------------------------------------------------------------------
# Parsing. Every helper tolerates missing or mistyped fields.
# --------------------------------------------------------------------------------------


def _indicators(body: Any) -> list[Indicator]:
    """Flatten the category / sub-category / items tree. Collection headers are listed like any item."""
    indicators: dict[str, Indicator] = {}
    for category in dicts(body):
        for sub_category in dicts(category.get("subCategory")):
            for item in dicts(sub_category.get("items")):
                code_id, label = integer(item.get("codeID")), text(item.get("label"))
                if code_id is None or label is None:
                    continue
                code = str(code_id)
                topics = [t for t in (text(category.get("category")), text(sub_category.get("subCategory"))) if t]
                indicators.setdefault(
                    code,
                    Indicator(
                        code=code,
                        name=label,
                        topics=tuple(dict.fromkeys(topics)),
                        source_url=LANDING_PAGE.format(code_id=code),
                        other_codes=(DATA360_CODES[code],) if code in DATA360_CODES else (),
                    ),
                )
    return list(indicators.values())


def _definition(record: dict[str, Any]) -> _Definition:
    countries = record.get("availableCountries")
    labels = [
        label
        for item in dicts(record.get("disaggregation"))
        if (label := text(item.get("label")) or text(item.get("name")))
    ]
    return _Definition(
        label=text(record.get("label")),
        description=text(record.get("codeDesc")),
        units=text(record.get("units")),
        first_year=integer(record.get("startYear")),
        last_year=integer(record.get("endYear")),
        countries=len(countries) if isinstance(countries, list) and countries else None,
        disaggregations=tuple(dict.fromkeys(labels)),
        landing_page=text(record.get("landingPage")),
        question=text(record.get("Question")),
        comment=text(record.get("Comment")),
    )


def _observation(record: dict[str, Any], code: str, iso3: str, unit: str | None) -> Observation | None:
    period = integer(record.get("dataYear"))
    answers = dicts(record.get("answer"))
    value, label = number_or_label(answers[0].get("value")) if answers else (None, None)
    if period is None or (value is None and label is None):
        return None
    notes = [text(record.get("dataNote"))]
    if source := text(record.get("dataSource")):
        notes.append(f"Source: {source}")
    if len(answers) > 1:
        notes.append(f"{len(answers)} answers published; the first is shown")
    return Observation(
        indicator=code, iso3=iso3, year=period, value=value, text=label, unit=unit,
        note="; ".join(n for n in notes if n) or None,
    )
