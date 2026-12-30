"""ICT indicator data behind one provider interface (REQ-FN-101..104, REQ-SW-001, ADR-007).

Two providers implement `IctProvider`: `DataHubV2Provider` (api.datahub.itu.int, the source the SRS
names) and `Data360Provider` (the World Bank mirror of the same ITU dataset). `IctSource` chooses
between them according to `ONE_ITU_ICT_SOURCE`:

* `datahub`: the ITU DataHub only. The World Bank host is never contacted.
* `data360`: the mirror only.
* `auto` (default): the ITU DataHub first. If it cannot be used (HTTP 403, 5xx after the retry,
  timeout, unparseable answer) the mirror answers and the result says so in a notice. The failure
  is remembered for 15 minutes so that later calls do not repeat the failed attempt.

The rest of this module is pure logic shared by both providers: matching an indicator code,
ranking a catalog search, choosing the total series and one unit, and comparing countries without
carrying a value from one year to another.
"""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from typing import Generic, Literal, Protocol, TypeVar

from pydantic import BaseModel

from ..governance import SourceSystem, utc_now
from .cache import CacheMiss, Fetched, Policy
from .http import UpstreamError

logger = logging.getLogger("one_itu.upstream.ict")

T = TypeVar("T")
IctMode = Literal["auto", "datahub", "data360"]
ICT_MODES: tuple[IctMode, ...] = ("auto", "datahub", "data360")
REFUSAL_MEMORY_S = 15 * 60


# --------------------------------------------------------------------------------------
# Records
# --------------------------------------------------------------------------------------


class Indicator(BaseModel, frozen=True):
    code: str                           # the provider's own identifier, e.g. "IT_NET_USER" or "11624"
    name: str
    unit: str | None = None
    description: str | None = None
    topics: tuple[str, ...] = ()
    first_year: int | None = None
    last_year: int | None = None
    periodicity: str | None = None
    source_url: str | None = None
    other_codes: tuple[str, ...] = ()   # the same indicator's identifiers in the other provider
    licence: str | None = None
    version_date: str | None = None


class Observation(BaseModel, frozen=True):
    indicator: str
    iso3: str
    year: int
    value: float | None                 # None for categorical observations; `text` then holds the category
    text: str | None = None
    unit: str | None = None
    unit_code: str | None = None
    breakdown: str = ""                 # "" = total series; otherwise e.g. "SEX=F"
    note: str | None = None


class Methodology(BaseModel, frozen=True):
    code: str
    name: str
    definition: str | None = None
    unit: str | None = None
    periodicity: str | None = None
    first_year: int | None = None
    last_year: int | None = None
    dimensions: tuple[str, ...] = ()
    countries_covered: int | None = None
    methodology: str | None = None
    caveats: tuple[str, ...] = ()
    licence_name: str | None = None
    licence_url: str | None = None
    source_organization: str | None = None
    source_url: str | None = None
    version_date: str | None = None


class IctProvider(Protocol):
    source_system: SourceSystem
    display_name: str

    async def catalog(self, policy: Policy) -> Fetched[list[Indicator]]: ...

    async def observations(
        self, indicators: Sequence[Indicator], iso3s: Sequence[str], policy: Policy
    ) -> Fetched[list[Observation]]: ...

    async def methodology(self, indicator: Indicator, policy: Policy) -> Fetched[Methodology]: ...

    def attribution(self, indicators: Sequence[Indicator]) -> list[str]:
        """Notices every result of this provider must carry."""
        ...


# --------------------------------------------------------------------------------------
# Provider selection
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Routed(Generic[T]):
    value: T
    provider: IctProvider
    notices: list[str] = field(default_factory=list)


class IctUnavailable(Exception):
    """No provider could answer and no cached answer exists."""

    def __init__(self, provider: IctProvider, error: UpstreamError, notices: list[str]) -> None:
        super().__init__(str(error))
        self.provider = provider
        self.error = error
        self.notices = notices


class IctSource:
    """Runs one operation against the provider(s) allowed by the configured mode."""

    def __init__(
        self,
        mode: IctMode,
        *,
        datahub: IctProvider | None,
        data360: IctProvider | None,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self.mode = mode
        self._datahub = datahub
        self._data360 = data360
        self._monotonic = monotonic
        self._refusal: tuple[float, str, str] | None = None  # (monotonic time, UTC time, reason)

    async def call(self, op: Callable[[IctProvider, Policy], Awaitable[T]]) -> Routed[T]:
        if self.mode == "auto" and self._datahub is not None and self._data360 is not None:
            return await self._call_auto(op, self._datahub, self._data360)
        provider = self._datahub if self.mode == "datahub" else self._data360
        if provider is None:
            raise RuntimeError(f"no ICT provider configured for mode {self.mode!r}")
        try:
            return Routed(await op(provider, "fetch_or_stale"), provider)
        except UpstreamError as exc:
            raise IctUnavailable(provider, exc, []) from exc

    async def _call_auto(
        self, op: Callable[[IctProvider, Policy], Awaitable[T]], datahub: IctProvider, data360: IctProvider
    ) -> Routed[T]:
        notice = self._remembered_refusal()
        if notice is None:
            try:
                return Routed(await op(datahub, "fetch_only"), datahub)
            except UpstreamError as exc:
                notice = self._remember_refusal(exc)
        notices = [notice]
        try:
            return Routed(await op(data360, "fetch_or_stale"), data360, notices)
        except UpstreamError as mirror_error:
            try:  # last resort: whatever the ITU DataHub answered earlier
                return Routed(await op(datahub, "cached_only"), datahub, notices)
            except (CacheMiss, UpstreamError):
                raise IctUnavailable(data360, mirror_error, notices) from mirror_error

    def _remember_refusal(self, exc: UpstreamError) -> str:
        self._refusal = (self._monotonic(), utc_now(), exc.reason)
        logger.warning("ITU DataHub unusable (%s); using the Data360 mirror for %d s", exc.reason, REFUSAL_MEMORY_S)
        return (
            f"The ITU DataHub API (api.datahub.itu.int) could not be used: {exc.reason}. "
            "The World Bank Data360 mirror of the same ITU dataset was used instead."
        )

    def _remembered_refusal(self) -> str | None:
        if self._refusal is None:
            return None
        at, at_utc, reason = self._refusal
        if self._monotonic() - at >= REFUSAL_MEMORY_S:
            self._refusal = None
            return None
        return (
            f"The ITU DataHub API (api.datahub.itu.int) could not be used at {at_utc}: {reason}. It is tried "
            f"again {REFUSAL_MEMORY_S // 60} minutes after that failure. The World Bank Data360 mirror of the "
            "same ITU dataset was used instead."
        )


# --------------------------------------------------------------------------------------
# Indicator codes and catalog search
# --------------------------------------------------------------------------------------


def find_indicator(catalog: Sequence[Indicator], code: str) -> list[Indicator]:
    """Indicators a public code refers to: none (unknown), one, or several (ambiguous crosswalk).

    The provider's own code wins. Otherwise the code is looked up among `other_codes`, which is
    how "11624" finds IT_NET_USER on Data360 and "IT_NET_USER" finds 11624 on the ITU DataHub.
    """
    wanted = code.strip().casefold()
    own = [ind for ind in catalog if ind.code.casefold() == wanted]
    if own:
        return own
    return [ind for ind in catalog if any(other.casefold() == wanted for other in ind.other_codes)]


_WORD = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset({"a", "an", "and", "at", "by", "for", "in", "of", "on", "or", "per", "the", "to", "with"})


def _words(text: str) -> list[str]:
    """Lower-case words with a plural "s" removed, so that "subscriptions" meets "subscription"."""
    words = _WORD.findall(text.casefold())
    return [w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w for w in words]


def search_terms(query: str) -> list[str]:
    terms = [w for w in _words(query) if w not in _STOPWORDS]
    return list(dict.fromkeys(terms))


def _score(indicator: Indicator, terms: Sequence[str]) -> float:
    fields = (
        (set(_words(indicator.code)) | {c.casefold() for c in indicator.other_codes}, 4.0),
        (set(_words(indicator.name)), 3.0),
        (set(_words(" ".join(indicator.topics))), 1.5),
        (set(_words(indicator.description or "")), 1.0),
    )
    score = 0.0
    matched = 0
    for term in terms:
        weight = max((w for words, w in fields if term in words), default=0.0)
        if weight:
            matched += 1
            score += weight
    if not matched:
        return 0.0
    # Indicators that contain every search term rank above those that contain a few heavy ones.
    return score * matched / len(terms) + (10.0 if matched == len(terms) else 0.0)


def rank_indicators(catalog: Sequence[Indicator], query: str, topic: str | None = None) -> list[Indicator]:
    """Deterministic keyword ranking: best score first, ties broken by indicator code."""
    pool = list(catalog)
    if topic:
        wanted = topic.strip().casefold()
        pool = [ind for ind in pool if any(wanted in name.casefold() for name in ind.topics)]
    whole = query.strip().casefold()
    exact = [ind for ind in pool if whole in {ind.code.casefold(), *(c.casefold() for c in ind.other_codes)}]
    terms = search_terms(query)
    scored = [(ind, _score(ind, terms)) for ind in pool if ind not in exact] if terms else []
    ranked = sorted((pair for pair in scored if pair[1] > 0), key=lambda pair: (-pair[1], pair[0].code))
    return exact + [ind for ind, _ in ranked]


def topic_names(catalog: Sequence[Indicator]) -> list[str]:
    return sorted({name for ind in catalog for name in ind.topics})


# --------------------------------------------------------------------------------------
# Series selection
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class UnitChoice:
    observations: list[Observation]   # total series in the chosen unit, ascending by year
    unit: str | None
    other_units: list[str]            # units the indicator is also published in
    breakdowns: list[str]             # breakdown labels seen when no total series exists


def _is_relative(obs: Observation) -> bool:
    """True for "per 100 inhabitants" and percentage units, which compare across countries."""
    label = (obs.unit or "").casefold()
    code = obs.unit_code or ""
    return "per 100" in label or "percent" in label or "%" in label or code.startswith("PT_") or "_10P2_" in code


def choose_total_series(observations: Sequence[Observation]) -> UnitChoice:
    """Keep the total series (no sex, age, urban/rural or other breakdown) in one unit.

    When an indicator is published in several units, a relative unit (per 100 inhabitants,
    percentage) is preferred; then the unit with the most observations; then the lowest unit code.
    """
    totals = [obs for obs in observations if not obs.breakdown]
    if not totals:
        return UnitChoice([], None, [], sorted({obs.breakdown for obs in observations}))
    by_unit: dict[tuple[str | None, str | None], list[Observation]] = {}
    for obs in totals:
        by_unit.setdefault((obs.unit_code, obs.unit), []).append(obs)
    ordered = sorted(
        by_unit.items(),
        key=lambda item: (not _is_relative(item[1][0]), -len(item[1]), item[0][0] or "", item[0][1] or ""),
    )
    (_, unit), chosen = ordered[0]
    others = [label or code or "unknown unit" for (code, label), _ in ordered[1:]]
    return UnitChoice(sorted(chosen, key=lambda obs: (obs.iso3, obs.year)), unit, others, [])


# --------------------------------------------------------------------------------------
# Comparison (REQ-FN-103)
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Comparison:
    latest: dict[str, Observation]              # iso3 -> latest observation; absent = no observation
    missing: list[str]                          # iso3 codes with no observation, in request order
    year_mismatch: bool                         # the latest years differ between countries
    latest_common_year: int | None              # latest year every country with data has a value for
    common: dict[str, Observation]              # iso3 -> observation of `latest_common_year`


def compare_latest(observations: Sequence[Observation], iso3s: Sequence[str]) -> Comparison:
    """Align countries on their latest observation. A value is never moved to another year."""
    by_country: dict[str, dict[int, Observation]] = {iso3: {} for iso3 in iso3s}
    for obs in observations:
        if obs.iso3 in by_country:
            by_country[obs.iso3][obs.year] = obs
    with_data = {iso3: years for iso3, years in by_country.items() if years}
    latest = {iso3: years[max(years)] for iso3, years in with_data.items()}
    shared = set.intersection(*(set(years) for years in with_data.values())) if len(with_data) > 1 else set()
    common_year = max(shared) if shared else None
    return Comparison(
        latest=latest,
        missing=[iso3 for iso3 in iso3s if iso3 not in with_data],
        year_mismatch=len({obs.year for obs in latest.values()}) > 1,
        latest_common_year=common_year,
        common={iso3: years[common_year] for iso3, years in with_data.items()} if common_year is not None else {},
    )
