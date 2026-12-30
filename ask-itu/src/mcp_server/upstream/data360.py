"""World Bank Data360 provider: the verified mirror of the ITU DataHub dataset (REQ-FN-101..104, REQ-FN-106).

Data360 republishes ITU DataHub country data as dataset `ITU_DH` (39 indicators on 2026-12-29).
The contract below was recorded from the live API on that date; the recordings are the test
fixtures in tests/fixtures/datahub/worldbank_data360/.

Behaviour of the API that this client works around:

* an unknown indicator or country is HTTP 200 with zero rows, never an error;
* `timePeriodFrom` or `timePeriodTo` alone is ignored, so years are filtered by the tools;
* one indicator returns several series (sex, age, urban/rural, skill level, several units), and a
  server-side `SEX=_T` filter drops indicators coded `_Z`. All rows are fetched and the total
  series is selected locally;
* at most 1000 rows per response (`skip` pages through the rest);
* the unit of a row is a code (`UNIT_MEASURE`) for which the API has no codelist.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any
from urllib.parse import parse_qs, urlsplit

from pydantic import TypeAdapter

from one_itu_common.config import Settings

from ..governance import SourceSystem
from .cache import ApiCache, Fetched, Policy
from .http import DATA360_HOST, UpstreamClient, unexpected_shape
from .ict import Indicator, Methodology, Observation
from .parsing import dicts, number_or_label, text, year

BASE_URL = f"https://{DATA360_HOST}/data360"
DATASET = "ITU_DH"

_CATALOG_QUERY = (
    f"&$filter=series_description/database_id eq '{DATASET}' and type eq 'indicator'"
    "&$select=series_description/idno,series_description/name,series_description/measurement_unit,"
    "series_description/definition_long,series_description/periodicity,series_description/time_periods,"
    "series_description/sources,series_description/topics,series_description/license,"
    "series_description/version_statement"
    "&$top=100"
)
_PAGE_ROWS = 1000
_MAX_PAGES = 6
_CODE = re.compile(r"^[A-Za-z0-9_]{1,60}$")
_TOTAL_CODES = frozenset({"_T", "_Z", "", None})
_BREAKDOWN_DIMENSIONS = ("SEX", "AGE", "URBANISATION", "COMP_BREAKDOWN_1", "COMP_BREAKDOWN_2", "COMP_BREAKDOWN_3")

# Data360 has no codelist endpoint. PT_POP, SB and SB_10P2_HB were matched against the metadata
# text and the values on 2026-12-29 (Kenya 2024: 126.48 SB_10P2_HB for 71 375 093 SB); the others
# follow the unit text of the indicators that use them.
UNIT_LABELS: dict[str, str] = {
    "PT_POP": "Percentage of population",
    "PT_HH": "Percentage of households",
    "PT_GNI_PS": "Percentage of GNI per person",
    "SB": "Subscriptions",
    "SB_10P2_HB": "Subscriptions per 100 inhabitants",
    "PPP": "Purchasing power parity dollars",
    "USD": "US dollars",
    "KBPS": "Kilobits per second",
    "MBIT_S": "Megabits per second",
    "CAT": "Categorical",
}

_INDICATORS = TypeAdapter(list[Indicator])
_OBSERVATIONS = TypeAdapter(list[Observation])


class Data360Provider:
    source_system: SourceSystem = "WB_DATA360_ITU_DH"
    display_name = "World Bank Data360 (ITU DataHub dataset)"

    def __init__(self, http: UpstreamClient, cache: ApiCache, settings: Settings) -> None:
        self._http = http
        self._cache = cache
        self._settings = settings

    def attribution(self, indicators: Sequence[Indicator]) -> list[str]:
        versions = sorted({ind.version_date for ind in indicators if ind.version_date})
        licences = sorted({ind.licence for ind in indicators if ind.licence})
        version = f"version date {', '.join(versions)}" if versions else "version date not stated"
        licence = f"licence {', '.join(licences)}" if licences else "licence not stated"
        return [
            "Source: the ITU DataHub dataset as republished by the World Bank Data360 API "
            f"(dataset {DATASET}, {version}, {licence}). This is a mirror, not the ITU API itself."
        ]

    # ---- catalog ---------------------------------------------------------------------

    async def catalog(self, policy: Policy) -> Fetched[list[Indicator]]:
        url = f"{BASE_URL}/metadata"

        async def fetch() -> list[dict[str, Any]]:
            body = await self._http.post_json(url, {"query": _CATALOG_QUERY})
            indicators = [ind for doc in _rows(body) if (ind := _indicator(doc)) is not None]
            if not indicators:
                raise unexpected_shape(DATA360_HOST)
            return [ind.model_dump(mode="json", exclude_defaults=True) for ind in indicators]

        result = await self._cache.through(
            source=self.source_system, endpoint="/data360/metadata", params={"catalog": DATASET},
            ttl_s=self._settings.ttl_catalog_s, fetch=fetch, policy=policy,
        )
        return Fetched(
            _INDICATORS.validate_python(result.payload), result.status, result.fetched_utc,
            f"POST {url} (indicator catalog of dataset {DATASET})", result.failure,
        )

    # ---- observations ----------------------------------------------------------------

    async def observations(
        self, indicators: Sequence[Indicator], iso3s: Sequence[str], policy: Policy
    ) -> Fetched[list[Observation]]:
        codes = sorted({ind.code for ind in indicators})
        areas = sorted(set(iso3s))
        url = f"{BASE_URL}/data"
        params = {"DATABASE_ID": DATASET, "INDICATOR": ",".join(codes), "REF_AREA": ",".join(areas)}
        units = {ind.code: ind.unit for ind in indicators}

        async def fetch() -> list[dict[str, Any]]:
            rows = await self._all_pages(url, params)
            wanted = [row for row in rows if _field(row, "INDICATOR") in units and _field(row, "REF_AREA") in areas]
            observations = [obs for row in wanted if (obs := _observation(row, units)) is not None]
            return [obs.model_dump(mode="json", exclude_defaults=True) for obs in observations]

        result = await self._cache.through(
            source=self.source_system, endpoint="/data360/data", params={"INDICATOR": codes, "REF_AREA": areas},
            ttl_s=self._settings.ttl_series_s, fetch=fetch, policy=policy,
        )
        link = f"{url}?" + "&".join(f"{key}={value}" for key, value in params.items())
        return Fetched(
            _OBSERVATIONS.validate_python(result.payload), result.status, result.fetched_utc,
            f"GET {link}", result.failure, link,
        )

    async def _all_pages(self, url: str, params: dict[str, str]) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for _ in range(_MAX_PAGES):
            page_params = {**params, "skip": str(len(rows))} if rows else params
            body = await self._http.get_json(url, page_params)
            page = _rows(body)
            rows.extend(page)
            total = body.get("count")
            if not isinstance(total, int) or len(rows) >= total or len(page) < _PAGE_ROWS:
                return rows
        # More rows than the gateway is prepared to read: an incomplete answer would look like missing data.
        raise unexpected_shape(DATA360_HOST)

    # ---- methodology -----------------------------------------------------------------

    async def methodology(self, indicator: Indicator, policy: Policy) -> Fetched[Methodology]:
        url = f"{BASE_URL}/metadata"
        # `indicator.code` comes from the catalog and matched `_CODE`; caller text never reaches this filter.
        query = (
            f"&$filter=series_description/idno eq '{indicator.code}' "
            f"and series_description/database_id eq '{DATASET}'"
        )

        async def fetch() -> dict[str, Any]:
            docs = _rows(await self._http.post_json(url, {"query": query}))
            description = docs[0].get("series_description") if docs else None
            if not isinstance(description, dict):
                raise unexpected_shape(DATA360_HOST)
            return _methodology(indicator, description).model_dump(mode="json", exclude_defaults=True)

        result = await self._cache.through(
            source=self.source_system, endpoint="/data360/metadata", params={"idno": indicator.code},
            ttl_s=self._settings.ttl_catalog_s, fetch=fetch, policy=policy,
        )
        return Fetched(
            Methodology.model_validate(result.payload), result.status, result.fetched_utc,
            f"POST {url} (metadata of {indicator.code} in dataset {DATASET})", result.failure,
        )


# --------------------------------------------------------------------------------------
# Parsing. Every helper tolerates missing or mistyped fields.
# --------------------------------------------------------------------------------------


def _rows(body: Any) -> list[dict[str, Any]]:
    """The `value` list of a Data360 answer. Anything else is an unusable answer."""
    if not isinstance(body, dict) or not isinstance(body.get("value"), list):
        raise unexpected_shape(DATA360_HOST)
    return [row for row in body["value"] if isinstance(row, dict)]


def _field(row: dict[str, Any], name: str) -> str | None:
    value = row.get(name)
    return value if isinstance(value, str) else None


def datahub_code_ids(uri: str | None) -> tuple[str, ...]:
    """ITU DataHub identifiers in a source link such as `https://datahub.itu.int/data/?i=100095&s=19306`.

    `s` (the series inside a collection) comes before `i` (the indicator or collection).
    """
    if not uri or urlsplit(uri).hostname != "datahub.itu.int":
        return ()
    query = parse_qs(urlsplit(uri).query)
    ids = [value for key in ("s", "i") for value in query.get(key, []) if value.isdigit()]
    return tuple(dict.fromkeys(ids))


def _indicator(doc: dict[str, Any]) -> Indicator | None:
    description = doc.get("series_description")
    if not isinstance(description, dict):
        return None
    code, name = text(description.get("idno")), text(description.get("name"))
    if code is None or name is None or not _CODE.match(code):
        return None
    periods = dicts(description.get("time_periods"))
    starts = [y for p in periods if (y := year(p.get("start"))) is not None]
    ends = [y for p in periods if (y := year(p.get("end"))) is not None]
    source_uri = next((uri for s in dicts(description.get("sources")) if (uri := text(s.get("uri")))), None)
    licence = next((n for item in dicts(description.get("license")) if (n := text(item.get("name")))), None)
    version = description.get("version_statement")
    return Indicator(
        code=code,
        name=name,
        unit=text(description.get("measurement_unit")),
        description=text(description.get("definition_long")),
        topics=tuple(dict.fromkeys(n for t in dicts(description.get("topics")) if (n := text(t.get("name"))))),
        first_year=min(starts) if starts else None,
        last_year=max(ends) if ends else None,
        periodicity=text(description.get("periodicity")),
        source_url=source_uri,
        other_codes=datahub_code_ids(source_uri),
        licence=licence,
        version_date=text(version.get("version_date")) if isinstance(version, dict) else None,
    )


def _observation(row: dict[str, Any], units: dict[str, str | None]) -> Observation | None:
    period = year(row.get("TIME_PERIOD"))
    value, label = number_or_label(row.get("OBS_VALUE"))  # categorical indicators publish a label
    if period is None or (value is None and label is None):
        return None
    code = text(row.get("UNIT_MEASURE"))
    indicator_unit = units.get(row["INDICATOR"])
    single_unit = indicator_unit if indicator_unit and "," not in indicator_unit else None
    notes = []
    if text(row.get("COMMENT_OBS")):
        notes.append(text(row.get("COMMENT_OBS")))
    if row.get("OBS_STATUS") not in (None, "", "A"):
        notes.append(f"Observation status code {row['OBS_STATUS']}")
    if row.get("UNIT_MULT") not in (None, 0, "0"):
        notes.append(f"Unit multiplier code {row['UNIT_MULT']} (value shown as published)")
    return Observation(
        indicator=row["INDICATOR"],
        iso3=row["REF_AREA"],
        year=period,
        value=value,
        text=label,
        unit=UNIT_LABELS.get(code or "") or single_unit or code,
        unit_code=code,
        breakdown="; ".join(
            f"{dim}={row[dim]}" for dim in _BREAKDOWN_DIMENSIONS if row.get(dim) not in _TOTAL_CODES
        ),
        note="; ".join(n for n in notes if n) or None,
    )


def _methodology(indicator: Indicator, description: dict[str, Any]) -> Methodology:
    periods = dicts(description.get("time_periods"))
    starts = [y for p in periods if (y := year(p.get("start"))) is not None]
    ends = [y for p in periods if (y := year(p.get("end"))) is not None]
    dimensions = [
        f"{label}: {detail}" if (detail := text(d.get("description"))) else label
        for d in dicts(description.get("dimensions"))
        if (label := text(d.get("label")))
    ]
    caveats = [
        f"{title}: {caveat}"
        for title, key in (("Limitation", "limitation"), ("Aggregation method", "aggregation_method"))
        if (caveat := text(description.get(key)))
    ]
    licence = next(iter(dicts(description.get("license"))), {})
    source = next(iter(dicts(description.get("sources"))), {})
    version = description.get("version_statement")
    countries = description.get("ref_country")
    return Methodology(
        code=indicator.code,
        name=text(description.get("name")) or indicator.name,
        definition=text(description.get("definition_long")) or text(description.get("definition_short")),
        unit=text(description.get("measurement_unit")),
        periodicity=text(description.get("periodicity")),
        first_year=min(starts) if starts else None,
        last_year=max(ends) if ends else None,
        dimensions=tuple(dimensions),
        countries_covered=len(countries) if isinstance(countries, list) and countries else None,
        methodology=text(description.get("methodology")),
        caveats=tuple(caveats),
        licence_name=text(licence.get("name")),
        licence_url=text(licence.get("uri")),
        source_organization=text(source.get("organization")),
        source_url=text(source.get("uri")),
        version_date=text(version.get("version_date")) if isinstance(version, dict) else None,
    )
