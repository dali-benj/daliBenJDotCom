"""Suite A, the Live Data MCP Bridge: five tools over public ICT indicators and ITU liaison statements.

Implements REQ-FN-101 (search_ict_indicators), REQ-FN-102 (get_country_indicator_series),
REQ-FN-103 (compare_countries_connectivity), REQ-FN-104 (get_indicator_methodology),
REQ-FN-105 (search_itu_liaison_statements), REQ-FN-106 (cache, stale fallback, sanitized upstream
errors), REQ-SC-002 (every country identifier is ISO 3166-1 alpha-3) and REQ-QA-001 (an upstream
outage fails only the call that needed it).

This module validates arguments and shapes results. Fetching, caching and source selection live
in `mcp_server.upstream`. Importing this module opens no connection: the upstream clients are built
on the first tool call, so the server and Suites B and C start without any network access.

Deviations from the SRS, decided after testing the real systems on 2026-12-29:

* ICT data may come from the World Bank Data360 mirror of the ITU DataHub dataset, because
  api.datahub.itu.int answered HTTP 403. Results say which source answered (`provenance.source_system`
  and a notice).
* The Datatracker resource is `/api/v1/liaisons/liaisonstatement/`, not the path in REQ-SW-002.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from datetime import date
from typing import Annotated, Any, TypeVar

from pydantic import Field

from one_itu_common.countries import Country, CountryLookupError, resolve_country

from ..governance import (
    Envelope,
    GatewayError,
    GovernedMCPServer,
    Provenance,
    SourceSystem,
    VerificationStatus,
    envelope,
    utc_now,
)
from ..upstream.cache import Fetched, Policy, ServedAs
from ..upstream.datatracker import (
    PUBLIC_PAGE,
    PURPOSE_NAMES,
    TAG_NAMES,
    Group,
    GroupSelection,
    LiaisonQuery,
    Statement,
    StudyGroupError,
    query_terms,
    resolve_study_group,
)
from ..upstream.datatracker import SOURCE_SYSTEM as DATATRACKER
from ..upstream.http import UpstreamError
from ..upstream.ict import (
    IctProvider,
    IctUnavailable,
    Indicator,
    Methodology,
    Observation,
    Routed,
    choose_total_series,
    compare_latest,
    find_indicator,
    rank_indicators,
    search_terms,
    topic_names,
)
from ..upstream.services import get_services

T = TypeVar("T")

_SEARCH_HINT = "Call search_ict_indicators to find a valid indicator code."
_OUTAGE_HINT = (
    "Try again later. The Radio Regulations and standards tools read a local corpus and do not depend on this source."
)
_DESCRIPTION_CHARS = 220
_TOPICS_SHOWN = 3
_SEVERITY: dict[ServedAs, int] = {"CACHE_HIT": 0, "LIVE": 1, "STALE_FALLBACK": 2}

CountryArg = Annotated[
    str,
    Field(
        min_length=2,
        max_length=80,
        description="Country as an English name, ISO 3166-1 alpha-2 or alpha-3 code, e.g. 'Kenya', 'KE', 'KEN'.",
    ),
]
IndicatorArg = Annotated[
    str,
    Field(
        min_length=1,
        max_length=60,
        pattern=r"^[A-Za-z0-9_.\-]+$",
        description=(
            "Indicator code from search_ict_indicators, e.g. 'IT_NET_USER'. The ITU DataHub numeric "
            "codeID of the same indicator (e.g. '11624') is also accepted."
        ),
    ),
]
YearArg = Annotated[int | None, Field(ge=1960, le=2100)]
DateArg = Annotated[str | None, Field(pattern=r"^\d{4}-\d{2}-\d{2}$")]


# --------------------------------------------------------------------------------------
# Shared helpers
# --------------------------------------------------------------------------------------


def _cache_status(*parts: Fetched[Any]) -> ServedAs:
    """One status for a result built from several cached pieces: stale beats live beats cache hit."""
    return max((part.status for part in parts), key=_SEVERITY.__getitem__)


def _stale_notices(label: str, *parts: Fetched[Any]) -> list[str]:
    notices = []
    for part in parts:
        if part.status == "STALE_FALLBACK":
            cause = f"{label} could not be reached ({part.failure.reason})" if part.failure else "No live source answered"
            notices.append(
                f"{cause}. This is the last answer stored by the gateway, fetched at {part.fetched_utc} (STALE_FALLBACK)."
            )
    return list(dict.fromkeys(notices))


def _unavailable(
    source: SourceSystem, label: str, endpoint: str, error: UpstreamError, notices: Sequence[str] = ()
) -> GatewayError:
    """The sanitized error for an upstream failure with nothing cached (REQ-FN-106)."""
    return GatewayError(
        "UPSTREAM_UNAVAILABLE",
        f"{label} is unavailable: {error.reason}. The gateway holds no stored answer for this request.",
        hint=_OUTAGE_HINT,
        status_code=502,
        notices=list(notices),
        provenance=Provenance(
            source_system=source,
            document_or_endpoint=endpoint,
            edition_or_fetched_utc=utc_now(),
            cache_status="LIVE",
            verification_status="NOT_FOUND",
        ),
    )


def _country(field: str, value: str) -> Country:
    """Resolve to ISO 3166-1 alpha-3 or raise a VALIDATION_ERROR that lists close matches (REQ-SC-002)."""
    try:
        return resolve_country(value)
    except CountryLookupError as exc:
        hint = f"Close matches: {'; '.join(exc.suggestions)}." if exc.suggestions else "No close match was found."
        raise GatewayError(
            "VALIDATION_ERROR",
            f"{field}: {exc}",
            hint=f"{hint} Send an English country name or an ISO 3166-1 alpha-2 or alpha-3 code.",
            details=[{"field": field, "rule": "ambiguous_country" if exc.ambiguous else "unknown_country", "message": str(exc)}],
        ) from exc


async def _ict(op: Callable[[IctProvider, Policy], Awaitable[T]]) -> Routed[T]:
    """Run one ICT operation against the configured source(s)."""
    try:
        return await get_services().ict.call(op)
    except IctUnavailable as exc:
        raise _unavailable(
            exc.provider.source_system, exc.provider.display_name, exc.error.host, exc.error, exc.notices
        ) from exc


def _ict_provenance(
    provider: IctProvider,
    primary: Fetched[Any],
    parts: Sequence[Fetched[Any]],
    anchors: Sequence[str],
    verification: VerificationStatus,
) -> Provenance:
    return Provenance(
        source_system=provider.source_system,
        document_or_endpoint=primary.endpoint,
        edition_or_fetched_utc=primary.fetched_utc,
        exact_anchors=list(dict.fromkeys(anchors)),
        cache_status=_cache_status(*parts),
        verification_status=verification,
    )


def _ict_notices(routed: Routed[Any], indicators: Sequence[Indicator], *parts: Fetched[Any]) -> list[str]:
    provider = routed.provider
    return [*routed.notices, *_stale_notices(provider.display_name, *parts), *provider.attribution(indicators)]


@dataclass(frozen=True)
class _Lookup:
    """What one ICT operation found: the catalog, the indicators each requested code names, the data."""

    catalog: Fetched[list[Indicator]]
    matches: dict[str, list[Indicator]]
    observations: Fetched[list[Observation]] | None = None
    methodology: Fetched[Methodology] | None = None

    def found(self) -> list[Indicator]:
        unique = {m[0].code: m[0] for m in self.matches.values() if len(m) == 1}
        return list(unique.values())


def _unknown_indicator(routed: Routed[_Lookup], requested: str) -> Envelope:
    """NOT_FOUND result for a code the source does not have, or that names several indicators."""
    lookup, provider = routed.value, routed.provider
    candidates = lookup.matches[requested]
    if candidates:
        message = f"'{requested}' names {len(candidates)} indicators in this source. Use one of the listed codes."
    else:
        message = f"'{requested}' is not an indicator code of {provider.display_name}."
    data = {
        "indicator_code": requested,
        "message": message,
        "hint": _SEARCH_HINT,
        "candidates": [{"indicator_code": ind.code, "name": ind.name} for ind in candidates],
        "corpus_boundary": {"source": provider.display_name, "indicators_available": len(lookup.catalog.value)},
    }
    return envelope(
        data=data,
        total_available=0,
        provenance=_ict_provenance(provider, lookup.catalog, [lookup.catalog], [], "NOT_FOUND"),
        notices=_ict_notices(routed, lookup.catalog.value, lookup.catalog),
    )


def _indicator_summary(indicator: Indicator, requested: str, unit: str | None) -> dict[str, Any]:
    summary = {"code": indicator.code, "name": indicator.name, "unit": unit, "source_url": indicator.source_url}
    if requested.casefold() != indicator.code.casefold():
        summary["requested_code"] = requested  # the crosswalk was used: say which code the data belongs to
    return summary


def _observation_note(obs: Observation) -> str | None:
    parts = [f"Categorical value: {obs.text}" if obs.text else None, obs.note]
    return "; ".join(p for p in parts if p) or None


def _anchor(obs: Observation) -> str:
    return f"{obs.indicator}:{obs.iso3}:{obs.year}"


def _other_units_notice(indicator: Indicator, unit: str | None, others: Sequence[str]) -> list[str]:
    if not others:
        return []
    return [
        f"{indicator.code} is also published in other units ({', '.join(others)}). "
        f"Values here are in: {unit or 'the unit named in the result'}."
    ]


# --------------------------------------------------------------------------------------
# Tools
# --------------------------------------------------------------------------------------


def register(mcp: GovernedMCPServer) -> None:
    """Register the five Suite A tools on the server."""

    @mcp.tool(title="Search ICT indicators")
    async def search_ict_indicators(
        query: Annotated[
            str,
            Field(min_length=2, max_length=120, description="Keywords, e.g. 'internet users', '5G coverage', 'fixed broadband'."),
        ],
        topic: Annotated[
            str | None,
            Field(max_length=60, description="Optional topic name filter, e.g. 'Affordability', 'Digital Skills', 'Telecom Networks'."),
        ] = None,
        limit: Annotated[int, Field(ge=1, le=20, description="Maximum number of indicators to return.")] = 10,
    ) -> Envelope:
        """Find ITU ICT indicators by keyword and return their codes, names, units and short descriptions.

        Use this first to get the `indicator_code` that the series, comparison and methodology tools
        need. Matching is a deterministic keyword ranking over the indicator catalog (code, name,
        topics, definition); it is not a semantic search. The catalog is the ITU DataHub indicator
        set, or the 39 ITU indicators republished by World Bank Data360 when that source answers.
        """
        if not search_terms(query):
            raise GatewayError(
                "VALIDATION_ERROR",
                "query contains no searchable word.",
                hint="Send one or more keywords such as 'mobile broadband' or an indicator code.",
                details=[{"field": "query", "rule": "no_search_terms", "message": "No letters or digits to search for"}],
            )

        routed = await _ict(lambda provider, policy: provider.catalog(policy))
        catalog = routed.value
        ranked = rank_indicators(catalog.value, query, topic)
        shown = ranked[:limit]
        data: dict[str, Any] = {
            "query": query,
            "topic": topic,
            "indicators": [
                {
                    "anchor": ind.code,
                    "indicator_code": ind.code,
                    "name": ind.name,
                    "unit": ind.unit,
                    "description": _shorten(ind.description),
                    "topics": list(ind.topics[:_TOPICS_SHOWN]),
                    "years_available": _years(ind.first_year, ind.last_year),
                    "source_url": ind.source_url,
                    **({"other_codes": list(ind.other_codes)} if ind.other_codes else {}),
                }
                for ind in shown
            ],
        }
        if not shown:
            data["message"] = "No indicator in the catalog matches these keywords" + (f" in topic '{topic}'." if topic else ".")
            data["available_topics"] = topic_names(catalog.value)
            data["corpus_boundary"] = {"source": routed.provider.display_name, "indicators_available": len(catalog.value)}
        anchors = [ind.code for ind in shown] + [ind.source_url for ind in shown if ind.source_url]
        return envelope(
            data=data,
            total_available=len(ranked),
            provenance=_ict_provenance(
                routed.provider, catalog, [catalog], anchors, "VERIFIED_EXACT" if shown else "NOT_FOUND"
            ),
            notices=_ict_notices(routed, catalog.value, catalog),
        )

    @mcp.tool(title="Get a country's indicator time series")
    async def get_country_indicator_series(
        country: CountryArg,
        indicator_code: IndicatorArg,
        start_year: Annotated[YearArg, Field(description="First year to return (inclusive). Omit for the full series.")] = None,
        end_year: Annotated[YearArg, Field(description="Last year to return (inclusive). Omit for the full series.")] = None,
    ) -> Envelope:
        """Return one country's yearly values for one ICT indicator, oldest year first.

        Each observation has `year`, `value`, `unit`, `note` and a citable `anchor` such as
        `IT_NET_USER:KEN:2024`. The country is normalized to ISO 3166-1 alpha-3. The total series is
        returned (no breakdown by sex, age or area). When an indicator is published in several
        units, the "per 100 inhabitants" or percentage unit is returned and the others are named in
        a notice. Values are exactly as published; nothing is estimated or interpolated.
        """
        if start_year is not None and end_year is not None and start_year > end_year:
            raise GatewayError(
                "VALIDATION_ERROR",
                "start_year is later than end_year.",
                hint="Swap the two years or omit one of them.",
                details=[{"field": "start_year", "rule": "year_order", "message": "Must not be later than end_year"}],
            )
        place = _country("country", country)

        async def op(provider: IctProvider, policy: Policy) -> _Lookup:
            catalog = await provider.catalog(policy)
            matches = {indicator_code: find_indicator(catalog.value, indicator_code)}
            if len(matches[indicator_code]) != 1:
                return _Lookup(catalog, matches)
            return _Lookup(catalog, matches, await provider.observations(matches[indicator_code], [place.iso3], policy))

        routed = await _ict(op)
        lookup = routed.value
        if lookup.observations is None:
            return _unknown_indicator(routed, indicator_code)

        indicator = lookup.found()[0]
        choice = choose_total_series(lookup.observations.value)
        series = [
            obs for obs in choice.observations
            if (start_year is None or obs.year >= start_year) and (end_year is None or obs.year <= end_year)
        ]
        data: dict[str, Any] = {
            "country": {"iso3": place.iso3, "name": place.name},
            "indicator": _indicator_summary(indicator, indicator_code, choice.unit or indicator.unit),
            "series": [
                {"year": obs.year, "value": obs.value, "unit": obs.unit, "note": _observation_note(obs), "anchor": _anchor(obs)}
                for obs in series
            ],
        }
        if not series:
            data["message"] = _empty_series_reason(indicator, place, choice.observations, choice.breakdowns, start_year, end_year)
        parts = [lookup.observations, lookup.catalog]
        anchors = [indicator.code, *(_anchor(obs) for obs in series), lookup.observations.url, indicator.source_url]
        return envelope(
            data=data,
            total_available=len(series),
            provenance=_ict_provenance(
                routed.provider, lookup.observations, parts, [a for a in anchors if a],
                "VERIFIED_EXACT" if series else "NOT_FOUND",
            ),
            notices=[
                *_ict_notices(routed, [indicator], *parts),
                *(_other_units_notice(indicator, choice.unit, choice.other_units) if series else []),
            ],
        )

    @mcp.tool(title="Compare countries on connectivity indicators")
    async def compare_countries_connectivity(
        countries: Annotated[
            list[CountryArg],
            Field(min_length=2, max_length=6, description="2 to 6 countries, each as a name, alpha-2 or alpha-3 code."),
        ],
        indicator_codes: Annotated[
            list[IndicatorArg],
            Field(min_length=1, max_length=5, description="1 to 5 indicator codes from search_ict_indicators."),
        ],
    ) -> Envelope:
        """Compare 2 to 6 countries on 1 to 5 ICT indicators, using each country's latest observation.

        For every indicator the result has one row per country with the latest `year` and `value`,
        `year_mismatch` (true when the countries' latest years differ), `missing` (countries with no
        observation), and `latest_common_year` with the values of that year when one exists. No
        value is ever interpolated or carried to another year: when years differ, say so.
        """
        by_iso3: dict[str, Country] = {}
        for position, name in enumerate(countries):
            place = _country(f"countries[{position}]", name)
            by_iso3.setdefault(place.iso3, place)
        places = list(by_iso3.values())
        if len(places) < 2:
            raise GatewayError(
                "VALIDATION_ERROR",
                "countries must name at least 2 different countries.",
                hint=f"All entries resolved to {places[0].name} ({places[0].iso3}).",
                details=[{"field": "countries", "rule": "distinct_countries", "message": "Fewer than 2 distinct countries"}],
            )
        requested = list(dict.fromkeys(indicator_codes))
        iso3s = [place.iso3 for place in places]

        async def op(provider: IctProvider, policy: Policy) -> _Lookup:
            catalog = await provider.catalog(policy)
            lookup = _Lookup(catalog, {code: find_indicator(catalog.value, code) for code in requested})
            if not lookup.found():
                return lookup
            return _Lookup(catalog, lookup.matches, await provider.observations(lookup.found(), iso3s, policy))

        routed = await _ict(op)
        lookup = routed.value
        observations = lookup.observations.value if lookup.observations else []
        comparisons: list[dict[str, Any]] = []
        notices: list[str] = []
        anchors: list[str] = []
        for code in requested:
            if len(lookup.matches[code]) != 1:
                comparisons.append(_unknown_comparison(code, lookup.matches[code]))
                continue
            indicator = lookup.matches[code][0]
            entry, entry_notices, entry_anchors = _comparison(
                indicator, code, [obs for obs in observations if obs.indicator == indicator.code], places
            )
            comparisons.append(entry)
            notices.extend(entry_notices)
            anchors.extend([indicator.code, *entry_anchors])

        values_found = sum(not row["missing"] for c in comparisons for row in c["rows"])
        complete = all(c["found"] and not c["missing"] for c in comparisons)
        verification: VerificationStatus = (
            "NOT_FOUND" if not values_found else "VERIFIED_EXACT" if complete else "PARTIAL_MATCH"
        )
        primary = lookup.observations or lookup.catalog
        parts = [primary, lookup.catalog]
        if lookup.observations and lookup.observations.url:
            anchors.append(lookup.observations.url)
        return envelope(
            data={"countries": [{"iso3": p.iso3, "name": p.name} for p in places], "comparisons": comparisons},
            total_available=len(comparisons),
            provenance=_ict_provenance(routed.provider, primary, parts, anchors, verification),
            notices=[*_ict_notices(routed, lookup.found() or lookup.catalog.value, *parts), *notices],
        )

    @mcp.tool(title="Get an indicator's methodology")
    async def get_indicator_methodology(indicator_code: IndicatorArg) -> Envelope:
        """Return the official definition, unit, collection scope, methodology and known caveats of one ICT indicator.

        Use it before interpreting or comparing values. Fields the source does not state are null;
        nothing is filled in. `licence` and `version_date` describe the dataset the text came from.
        """

        async def op(provider: IctProvider, policy: Policy) -> _Lookup:
            catalog = await provider.catalog(policy)
            matches = {indicator_code: find_indicator(catalog.value, indicator_code)}
            if len(matches[indicator_code]) != 1:
                return _Lookup(catalog, matches)
            return _Lookup(catalog, matches, methodology=await provider.methodology(matches[indicator_code][0], policy))

        routed = await _ict(op)
        lookup = routed.value
        if lookup.methodology is None:
            return _unknown_indicator(routed, indicator_code)

        indicator, meta = lookup.found()[0], lookup.methodology.value
        licence = {"name": meta.licence_name, "url": meta.licence_url} if meta.licence_name or meta.licence_url else None
        data = {
            **_indicator_summary(indicator, indicator_code, meta.unit),
            "name": meta.name,
            "anchor": indicator.code,
            "definition": meta.definition,
            "scope": {
                "periodicity": meta.periodicity,
                "years": _years(meta.first_year, meta.last_year),
                "dimensions": list(meta.dimensions),
                "countries_covered": meta.countries_covered,
            },
            "methodology": meta.methodology,
            "caveats": list(meta.caveats),
            "licence": licence,
            "source": {"organization": meta.source_organization, "url": meta.source_url},
            "version_date": meta.version_date,
        }
        parts = [lookup.methodology, lookup.catalog]
        anchors = [indicator.code, meta.source_url, meta.licence_url, lookup.methodology.url]
        return envelope(
            data=data,
            total_available=1,
            provenance=_ict_provenance(
                routed.provider, lookup.methodology, parts, [a for a in anchors if a], "VERIFIED_EXACT"
            ),
            notices=_ict_notices(routed, [indicator], *parts),
        )

    @mcp.tool(title="Search ITU liaison statements at the IETF")
    async def search_itu_liaison_statements(
        query: Annotated[
            str | None,
            Field(max_length=200, description="Keywords that must all occur in the statement title, e.g. 'IMT-2030 roadmap'. Omit to list the newest."),
        ] = None,
        study_group: Annotated[
            str | None,
            Field(
                max_length=60,
                description=(
                    "ITU group that sent or received the statement: 'SG13', 'ITU-T SG17', 'ITU-R', 'ITU-T', 'ITU-D', "
                    "'WP5D', 'TSAG' or a Datatracker acronym such as 'itu-t-jca-imt2020'. Omit for all ITU groups."
                ),
            ),
        ] = None,
        action_required: Annotated[
            bool | None,
            Field(description="true: only statements whose purpose is 'For action'. false: only the other purposes. Omit for all."),
        ] = None,
        since_date: Annotated[DateArg, Field(description="Earliest posted date, YYYY-MM-DD (UTC, inclusive).")] = None,
        until_date: Annotated[DateArg, Field(description="Latest posted date, YYYY-MM-DD (UTC, inclusive).")] = None,
        limit: Annotated[int, Field(ge=1, le=25, description="Maximum number of statements to return.")] = 10,
    ) -> Envelope:
        """Search liaison statements exchanged between ITU groups and the IETF, newest posted first.

        Source: the IETF Datatracker. Returns title, sender and recipient groups, posted date (UTC),
        deadline, purpose, tags, state and the official URL of each statement. Statements both from
        and to the selected ITU groups are included. A study group includes its questions and
        working parties. `action_required=true` means the sender marked the purpose "For action";
        it does not tell whether the action was taken (see the "Action Required" / "Action Taken"
        tags). Only posted statements are returned, and `query` searches titles, not bodies.
        """
        since, until = _date("since_date", since_date), _date("until_date", until_date)
        if since and until and since > until:
            raise GatewayError(
                "VALIDATION_ERROR",
                "since_date is later than until_date.",
                hint="Swap the two dates or omit one of them.",
                details=[{"field": "since_date", "rule": "date_order", "message": "Must not be later than until_date"}],
            )
        liaisons = get_services().liaisons
        try:
            catalogue = await liaisons.itu_groups()
            selection = _study_group(study_group, catalogue.value)
            terms = query_terms(query)
            page = await liaisons.search(
                LiaisonQuery(terms, selection.ids, action_required, since, until, limit), catalogue.value
            )
        except UpstreamError as exc:
            raise _unavailable(DATATRACKER, "The IETF Datatracker", exc.host, exc) from exc

        statements = [_liaison_record(s) for s in page.value.statements]
        data: dict[str, Any] = {
            "filters": {
                "title_words": list(terms),
                "groups": selection.label,
                "action_required": action_required,
                "since_date": since_date,
                "until_date": until_date,
            },
            "statements": statements,
        }
        notices = [*selection.notices, *_stale_notices("The IETF Datatracker", page, catalogue)]
        undated = [f"IETF-LS-{s.id}" for s in page.value.statements if s.date_from == "submitted"]
        if undated:
            notices.append(f"No posted event exists for {', '.join(undated)}; the submitted date is shown instead.")
        if query and not terms:
            notices.append("query held no searchable word after common words were removed; it was ignored.")
        if not statements:
            data["message"] = (
                "No posted liaison statement matches these filters. This is the state of the IETF Datatracker, "
                "not an error: some groups have few or old records, and widening date_from can show older ones."
            )
        elif page.value.total is None:
            notices.append("More statements match than the gateway read. Narrow the filters or the date range to see older ones.")
        return envelope(
            data=data,
            total_available=page.value.total,
            provenance=Provenance(
                source_system=DATATRACKER,
                document_or_endpoint=page.endpoint,
                edition_or_fetched_utc=page.fetched_utc,
                exact_anchors=[s["anchor"] for s in statements] + [s["source_url"] for s in statements],
                cache_status=_cache_status(page, catalogue),
                verification_status="VERIFIED_EXACT",
            ),
            notices=notices,
        )


# --------------------------------------------------------------------------------------
# Result shaping
# --------------------------------------------------------------------------------------


def _shorten(text: str | None) -> str | None:
    if text is None or len(text) <= _DESCRIPTION_CHARS:
        return text
    return text[:_DESCRIPTION_CHARS].rsplit(" ", 1)[0] + " …"


def _years(first: int | None, last: int | None) -> dict[str, int | None] | None:
    return {"start": first, "end": last} if first is not None or last is not None else None


def _empty_series_reason(
    indicator: Indicator,
    place: Country,
    totals: Sequence[Observation],
    breakdowns: Sequence[str],
    start_year: int | None,
    end_year: int | None,
) -> str:
    if totals:
        years = sorted(obs.year for obs in totals)
        asked = f"{start_year or 'the start'} to {end_year or 'the latest year'}"
        return (
            f"{indicator.code} has no observation for {place.name} ({place.iso3}) from {asked}. "
            f"Years with data: {years[0]} to {years[-1]}."
        )
    if breakdowns:
        return (
            f"{indicator.code} is published for {place.name} ({place.iso3}) only by breakdown "
            f"({', '.join(breakdowns)}), with no total series. This tool returns total series only."
        )
    return (
        f"The indicator {indicator.code} exists, but the source publishes no observation of it "
        f"for {place.name} ({place.iso3})."
    )


def _unknown_comparison(code: str, candidates: Sequence[Indicator]) -> dict[str, Any]:
    if candidates:
        message = f"'{code}' names {len(candidates)} indicators: {', '.join(ind.code for ind in candidates)}. Use one of them."
    else:
        message = f"'{code}' is not an indicator code of this source. {_SEARCH_HINT}"
    return {
        "indicator": {"code": code}, "found": False, "message": message, "rows": [],
        "year_mismatch": False, "missing": [], "latest_common_year": None, "latest_common_values": [],
    }


def _comparison(
    indicator: Indicator, requested: str, observations: Sequence[Observation], places: Sequence[Country]
) -> tuple[dict[str, Any], list[str], list[str]]:
    """One indicator's comparison block, its notices and its anchors."""
    choice = choose_total_series(observations)
    result = compare_latest(choice.observations, [place.iso3 for place in places])
    rows = []
    for place in places:
        obs = result.latest.get(place.iso3)
        rows.append({
            "iso3": place.iso3,
            "name": place.name,
            "year": obs.year if obs else None,
            "value": obs.value if obs else None,
            "unit": obs.unit if obs else None,
            "anchor": _anchor(obs) if obs else None,
            "missing": obs is None,
            **({"note": note} if obs and (note := _observation_note(obs)) else {}),
        })
    common = [
        {"iso3": place.iso3, "value": result.common[place.iso3].value, "anchor": _anchor(result.common[place.iso3])}
        for place in places if place.iso3 in result.common
    ]
    entry = {
        "indicator": _indicator_summary(indicator, requested, choice.unit or indicator.unit),
        "found": True,
        "rows": rows,
        "year_mismatch": result.year_mismatch,
        "missing": result.missing,
        "latest_common_year": result.latest_common_year,
        "latest_common_values": common,
    }
    notices = _other_units_notice(indicator, choice.unit, choice.other_units)
    if result.year_mismatch:
        latest = ", ".join(f"{iso3} {obs.year}" for iso3, obs in result.latest.items())
        shared = (
            f"The latest year all of them report is {result.latest_common_year}."
            if result.latest_common_year is not None else "They share no year."
        )
        notices.append(f"{indicator.code}: the latest years differ ({latest}), so the latest values are not for the same year. {shared}")
    # A country that is published only by breakdown (per sex, age, skill level ...) has observations
    # but no total to compare. Saying "no observation" for it would be false.
    breakdowns = {
        iso3: sorted({obs.breakdown for obs in observations if obs.iso3 == iso3 and obs.breakdown})
        for iso3 in result.missing
    }
    without_data = [iso3 for iso3 in result.missing if not breakdowns[iso3]]
    if without_data:
        notices.append(f"{indicator.code}: no observation for {', '.join(without_data)}.")
    for iso3 in result.missing:
        if breakdowns[iso3]:
            notices.append(
                f"{indicator.code}: {iso3} is published only by breakdown ({', '.join(breakdowns[iso3])}), "
                "with no total series. This tool compares total series only."
            )
    anchors = [row["anchor"] for row in rows if row["anchor"]] + [item["anchor"] for item in common]
    return entry, notices, anchors


def _date(field: str, value: str | None) -> date | None:
    if value is None:
        return None
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise GatewayError(
            "VALIDATION_ERROR",
            f"{field} is not a calendar date.",
            hint="Use YYYY-MM-DD, for example 2026-03-31.",
            details=[{"field": field, "rule": "invalid_date", "message": "Not a valid calendar date"}],
        ) from exc


def _study_group(value: str | None, catalogue: Sequence[Group]) -> GroupSelection:
    """Resolve `study_group`; no value means every ITU group."""
    try:
        return resolve_study_group(value if value and value.strip() else "ITU", catalogue)
    except StudyGroupError as exc:
        close = f" Did you mean: {', '.join(exc.close)}?" if exc.close else ""
        raise GatewayError(
            "VALIDATION_ERROR",
            f"study_group: {exc}.{close}",
            hint="Valid choices: " + ", ".join(exc.choices) + ".",
            details=[{"field": "study_group", "rule": "unknown_group", "message": str(exc)}],
        ) from exc


def _liaison_record(statement: Statement) -> dict[str, Any]:
    return {
        "anchor": f"IETF-LS-{statement.id}",
        "id": statement.id,
        "title": statement.title,
        "from": list(statement.from_groups),
        "to": list(statement.to_groups),
        "posted_date": statement.posted_date,
        "deadline": statement.deadline,
        "purpose": PURPOSE_NAMES.get(statement.purpose or "", statement.purpose),
        "action_required": statement.purpose == "action",
        "tags": [TAG_NAMES.get(tag, tag) for tag in statement.tags],
        "state": statement.state,
        "source_url": PUBLIC_PAGE.format(id=statement.id),
    }
