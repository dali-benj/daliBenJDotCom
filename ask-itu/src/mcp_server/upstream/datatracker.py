"""IETF Datatracker client for ITU liaison statements (REQ-FN-105, REQ-SW-002, REQ-FN-106).

Verified against the live API on 2026-12-29. Three facts differ from the SRS and shape this module:

* the resource is `/api/v1/liaisons/liaisonstatement/` (plural `liaisons`);
* a statement carries no date. The posted date is the `time` of its `posted` event in
  `/api/v1/liaisons/liaisonstatementevent/`;
* filters cannot be OR-ed across fields, so "from ITU or to ITU" is two requests.

Traps of the API that the code below avoids:

* an unknown filter name is silently ignored and returns everything, so every request is built
  from the whitelists `_STATEMENT_FILTERS`, `_EVENT_FILTERS` and `_GROUP_FILTERS`;
* a filter through `from_groups` / `to_groups` returns one row per matching group, so rows are
  de-duplicated by statement id and `meta.total_count` is never reported as a count;
* `itu-t-sg-2` is a prefix of `itu-t-sg-20` and `itu-t-sg-21`, and `parent` is unreliable, so
  study groups are resolved locally against the cached catalogue of ITU groups, to group ids;
* ordering by `-id` is only roughly newest first, so results are sorted on the posted time.

Two query plans, chosen by whether the caller gave search words:

* no words: events first. `posted` events filtered by group, purpose and date come back newest
  first; then the statements of the newest ones are fetched by id.
* words: statements first, filtered by title, group and purpose; then their posted events.

Contact names and e-mail addresses in the upstream records are never read into results.
"""

from __future__ import annotations

import difflib
import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Any

from pydantic import BaseModel, TypeAdapter

from one_itu_common.config import Settings

from ..governance import SourceSystem
from .cache import ApiCache, Fetched
from .http import DATATRACKER_HOST, UpstreamClient, unexpected_shape
from .parsing import dicts, integer, text

SOURCE_SYSTEM: SourceSystem = "IETF_DATATRACKER_V1"
BASE_URL = f"https://{DATATRACKER_HOST}/api/v1"
STATEMENTS_URL = f"{BASE_URL}/liaisons/liaisonstatement/"
EVENTS_URL = f"{BASE_URL}/liaisons/liaisonstatementevent/"
GROUPS_URL = f"{BASE_URL}/group/group/"
PUBLIC_PAGE = f"https://{DATATRACKER_HOST}/liaison/{{id}}/"

PURPOSE_NAMES = {"action": "For action", "comment": "For comment", "info": "For information", "response": "In response"}
TAG_NAMES = {"required": "Action Required", "taken": "Action Taken"}
_NOT_ACTION = "comment,info,response"

_STATEMENT_FILTERS = frozenset({
    "from_groups__in", "to_groups__in", "id__in", "state", "purpose", "purpose__in",
    "title__icontains", "title__iregex", "order_by", "limit", "offset",
})
_EVENT_FILTERS = frozenset({
    "type", "statement__in", "statement__state", "statement__from_groups__in", "statement__to_groups__in",
    "statement__purpose", "statement__purpose__in", "time__gte", "time__lt", "limit", "offset",
})
_GROUP_FILTERS = frozenset({"acronym__istartswith", "id__in", "limit", "offset"})

_PAGE = 100            # statements are about 3.5 KB each: keep pages small
_MAX_PAGES = 3         # per direction; beyond this the result is reported as incomplete
_EVENT_PAGE = 1000     # the API maximum; events are small
_ID_CHUNK = 200        # ids per `__in` filter (a 242-id URL was verified)
_MAX_TERMS = 6

_TERM = re.compile(r"[A-Za-z0-9][A-Za-z0-9.+\-]*")
_REGEX_SPECIAL = re.compile(r"([.+])")  # the only regex metacharacters a search word can contain
_STOPWORDS = frozenset({
    "a", "an", "and", "the", "of", "on", "for", "to", "from", "in", "about", "with",
    "liaison", "liaisons", "statement", "statements",
})


# --------------------------------------------------------------------------------------
# Records
# --------------------------------------------------------------------------------------


class Group(BaseModel, frozen=True):
    id: int
    acronym: str
    name: str


class Statement(BaseModel, frozen=True):
    id: int
    title: str
    from_groups: tuple[str, ...]     # group names
    to_groups: tuple[str, ...]
    posted_utc: str | None           # time of the `posted` event, or of `submitted` when none exists
    date_from: str = "posted"        # which event `posted_utc` came from: posted, submitted or none
    deadline: str | None = None
    purpose: str | None = None       # slug: action, comment, info, response
    tags: tuple[str, ...] = ()       # slugs: required, taken
    state: str | None = None

    @property
    def posted_date(self) -> str | None:
        return self.posted_utc[:10] if self.posted_utc else None


class LiaisonPage(BaseModel, frozen=True):
    statements: tuple[Statement, ...]
    total: int | None                # exact number of matching statements, when every page was read


@dataclass(frozen=True)
class LiaisonQuery:
    terms: tuple[str, ...]
    group_ids: tuple[int, ...]
    action_required: bool | None
    since: date | None
    until: date | None
    limit: int

    def cache_params(self) -> dict[str, Any]:
        return {
            "terms": sorted(term.casefold() for term in self.terms),
            "groups": sorted(self.group_ids),
            "action": self.action_required,
            "since": self.since.isoformat() if self.since else None,
            "until": self.until.isoformat() if self.until else None,
            "limit": self.limit,
        }


# --------------------------------------------------------------------------------------
# Search words
# --------------------------------------------------------------------------------------


def query_terms(query: str | None) -> tuple[str, ...]:
    """Search words of a free-text query. Only letters, digits, '.', '+' and '-' survive."""
    if not query:
        return ()
    words = [w.rstrip(".+-") for w in _TERM.findall(query)]
    kept = [w for w in words if w and w.casefold() not in _STOPWORDS]
    return tuple(dict.fromkeys(kept))[:_MAX_TERMS]


def title_filter(terms: Sequence[str]) -> dict[str, str]:
    """One word: substring match. Several: every word must occur, in any order (PostgreSQL lookaheads)."""
    if len(terms) == 1:
        return {"title__icontains": terms[0]}
    escaped = [_REGEX_SPECIAL.sub(r"\\\1", term) for term in terms]
    return {"title__iregex": "".join(f"(?=.*{term})" for term in escaped)}


# --------------------------------------------------------------------------------------
# Study group resolution
# --------------------------------------------------------------------------------------


class StudyGroupError(ValueError):
    """`study_group` names no group in the catalogue. `choices` lists accepted spellings."""

    def __init__(self, query: str, choices: list[str], close: list[str]) -> None:
        super().__init__(f"{query!r} is not an ITU group known to the IETF Datatracker")
        self.query = query
        self.choices = choices
        self.close = close


@dataclass(frozen=True)
class GroupSelection:
    groups: tuple[Group, ...]
    label: str
    notices: tuple[str, ...] = ()

    @property
    def ids(self) -> tuple[int, ...]:
        return tuple(sorted(group.id for group in self.groups))


_SECTORS = {"t": "ITU-T", "r": "ITU-R", "d": "ITU-D"}
_SG_FORM = re.compile(r"(?:itu([trd]))?sg(\d{1,2})")


def _key(value: str) -> str:
    """Comparison key: "ITU-T Study Group 13", "itu-t-sg-13" and "ITU-T SG13" all give "itutsg13"."""
    squeezed = re.sub(r"[^a-z0-9]", "", value.casefold())
    return squeezed.replace("studygroup", "sg").replace("workingparty", "wp")


def _sector(group: Group) -> str | None:
    if group.acronym.startswith("itu-r"):
        return "r"
    if group.acronym.startswith("itu-d"):
        return "d"
    if group.acronym.startswith(("itu-t", "itut")):
        return "t"
    return None


def _study_group_number(group: Group) -> tuple[str, int] | None:
    """(sector, number) of the study group a group is or belongs to, e.g. ("t", 13) for itu-t-sg-13-q7."""
    patterns = (
        (r"itu-t-sg-(\d+)(?:-.+)?", "t"),   # itu-t-sg-13, itu-t-sg-13-q7, itu-t-sg-17-tsb
        (r"itu-tsbsg-(\d+)", "t"),          # secretariat of a study group
        (r"itu-t-wp-\d+-(\d+)", "t"),       # itu-t-wp-5-13 = Working Party 5 of SG13
        (r"itu-d-sg-?(\d+)(?:-.+)?", "d"),
    )
    for pattern, sector in patterns:
        if match := re.fullmatch(pattern, group.acronym):
            return sector, int(match.group(1))
    return None


def study_group_choices(catalogue: Sequence[Group]) -> list[str]:
    """Accepted spellings, for error messages: sectors, study groups, then every other group name."""
    found = {number for group in catalogue if (number := _study_group_number(group))}
    numbers = sorted(found, key=lambda item: (item[0] != "t", item[1]))
    study_groups = [f"SG{n}" if sector == "t" else f"{_SECTORS[sector]} SG{n}" for sector, n in numbers]
    others = sorted(
        group.name for group in catalogue
        if _study_group_number(group) is None and group.acronym not in {"itu", "itu-t", "itu-r", "itu-d"}
    )
    return ["ITU-T", "ITU-R", "ITU-D", *study_groups, *others]


def resolve_study_group(value: str, catalogue: Sequence[Group]) -> GroupSelection:
    """Turn "SG13", "ITU-T SG 13", "itu-t-sg-13", "ITU-R", "WP5D" or "TSAG" into Datatracker groups.

    A study group includes its questions, working parties and secretariat. "SG2" never matches
    SG20 or SG21: groups are compared on the parsed number, not on an acronym prefix.
    """
    key = _key(value)
    if key == "itu":
        return GroupSelection(tuple(catalogue), "all ITU groups")
    if key in ("itut", "itur", "itud"):
        sector = key[-1]
        members = tuple(group for group in catalogue if _sector(group) == sector)
        if members:
            return GroupSelection(members, f"{_SECTORS[sector]} (all its groups)")
    elif match := _SG_FORM.fullmatch(key):
        sector, number = match.group(1) or "t", int(match.group(2))
        members = tuple(group for group in catalogue if _study_group_number(group) == (sector, number))
        if members:
            notices = []
            if match.group(1) is None and any(_study_group_number(g) == ("d", number) for g in catalogue):
                notices.append(
                    f"'{value}' was read as ITU-T Study Group {number}. Pass 'ITU-D SG{number}' for the ITU-D study group."
                )
            return GroupSelection(members, f"{_SECTORS[sector]} SG{number} and its sub-groups", tuple(notices))
    elif key:
        accepted = {key, *(prefix + key for prefix in ("itu", "itut", "itur", "itud"))}
        named = [group for group in catalogue if _key(group.acronym) in accepted or _key(group.name) in accepted]
        if named:
            prefixes = tuple(f"{group.acronym}-" for group in named)
            members = tuple(group for group in catalogue if group in named or group.acronym.startswith(prefixes))
            return GroupSelection(members, ", ".join(sorted(group.name for group in named)))

    choices = study_group_choices(catalogue)
    by_key = {_key(choice): choice for choice in choices}
    close = difflib.get_close_matches(key, list(by_key), n=5, cutoff=0.6)
    raise StudyGroupError(value, choices, [by_key[k] for k in close])


# --------------------------------------------------------------------------------------
# Client
# --------------------------------------------------------------------------------------

_GROUPS = TypeAdapter(list[Group])


@dataclass(frozen=True)
class _Hit:
    """One matching upstream statement record with its date."""

    record: dict[str, Any]
    when: str | None
    date_from: str


class DatatrackerClient:
    def __init__(self, http: UpstreamClient, cache: ApiCache, settings: Settings) -> None:
        self._http = http
        self._cache = cache
        self._settings = settings

    async def itu_groups(self) -> Fetched[list[Group]]:
        """Every group whose acronym starts with "itu" (82 on 2026-12-29). Cached for 24 hours."""

        async def fetch() -> list[dict[str, Any]]:
            objects, _ = await self._pages(GROUPS_URL, {"acronym__istartswith": "itu"}, _GROUP_FILTERS, 200, 5)
            groups = [group for obj in objects if (group := _group(obj)) is not None]
            if not groups:
                raise unexpected_shape(DATATRACKER_HOST)
            return [group.model_dump(mode="json") for group in groups]

        result = await self._cache.through(
            source=SOURCE_SYSTEM, endpoint="/api/v1/group/group/", params={"acronym__istartswith": "itu"},
            ttl_s=self._settings.ttl_catalog_s, fetch=fetch,
        )
        url = f"{GROUPS_URL}?acronym__istartswith=itu&limit=200"
        return Fetched(
            _GROUPS.validate_python(result.payload), result.status, result.fetched_utc, f"GET {url}", result.failure, url
        )

    async def search(self, query: LiaisonQuery, catalogue: Sequence[Group]) -> Fetched[LiaisonPage]:
        """Posted liaison statements to or from the selected groups, newest posted first. Cached for 1 hour."""

        async def fetch() -> dict[str, Any]:
            hits, total = await (self._search_by_title(query) if query.terms else self._search_by_date(query))
            names = await self._group_names(hits, catalogue)
            page = LiaisonPage(statements=tuple(_statement(hit, names) for hit in hits), total=total)
            return page.model_dump(mode="json")

        result = await self._cache.through(
            source=SOURCE_SYSTEM, endpoint="/api/v1/liaisons/liaisonstatement/", params=query.cache_params(),
            ttl_s=self._settings.ttl_liaison_s, fetch=fetch,
        )
        endpoint = f"GET {STATEMENTS_URL} joined with GET {EVENTS_URL} (posted dates)"
        return Fetched(
            LiaisonPage.model_validate(result.payload), result.status, result.fetched_utc, endpoint, result.failure
        )

    # ---- plan without search words: events first -------------------------------------

    async def _search_by_date(self, query: LiaisonQuery) -> tuple[list[_Hit], int | None]:
        filters = {"type": "posted", "statement__state": "posted", **_purpose_filter(query, "statement__")}
        if query.since:
            filters["time__gte"] = query.since.isoformat()
        if query.until:
            filters["time__lt"] = (query.until + timedelta(days=1)).isoformat()  # `until` is inclusive
        ids = ",".join(str(i) for i in query.group_ids)

        posted: dict[int, str] = {}
        complete = True
        for direction in ("statement__from_groups__in", "statement__to_groups__in"):
            times, exhausted = await self._newest_posted({**filters, direction: ids}, query.limit)
            complete = complete and exhausted
            for statement_id, when in times.items():
                posted[statement_id] = min(when, posted.get(statement_id, when))

        newest = sorted(posted, key=lambda i: (posted[i], i), reverse=True)[: query.limit]
        records = await self._statements_by_id(newest)
        hits = [_Hit(records[i], posted[i], "posted") for i in newest if i in records]
        return hits, len(posted) if complete else None

    async def _newest_posted(self, filters: dict[str, str], wanted: int) -> tuple[dict[int, str], bool]:
        """Posted times of at least the `wanted` newest statements, and whether every event was read.

        The event list is newest first. Join duplicates make a page hold fewer statements than rows,
        so pages are read until enough distinct statements are seen.
        """
        times: dict[int, str] = {}
        for page in range(_MAX_PAGES):
            params = {**filters, "limit": str(_PAGE), "offset": str(page * _PAGE)}
            body = await self._get(EVENTS_URL, params, _EVENT_FILTERS)
            _collect_times(_objects(body), times)
            if not _has_next(body):
                return times, True
            if len(times) >= wanted:
                break
        return times, False

    async def _statements_by_id(self, ids: Sequence[int]) -> dict[int, dict[str, Any]]:
        records: dict[int, dict[str, Any]] = {}
        for chunk in _chunks(ids, _ID_CHUNK):
            params = {"id__in": ",".join(str(i) for i in chunk), "limit": str(len(chunk))}
            for obj in _objects(await self._get(STATEMENTS_URL, params, _STATEMENT_FILTERS)):
                if (statement_id := integer(obj.get("id"))) is not None:
                    records[statement_id] = obj
        return records

    # ---- plan with search words: statements first ------------------------------------

    async def _search_by_title(self, query: LiaisonQuery) -> tuple[list[_Hit], int | None]:
        filters = {"state": "posted", "order_by": "-id", **title_filter(query.terms), **_purpose_filter(query, "")}
        ids = ",".join(str(i) for i in query.group_ids)

        records: dict[int, dict[str, Any]] = {}
        complete = True
        for direction in ("from_groups__in", "to_groups__in"):
            objects, exhausted = await self._pages(
                STATEMENTS_URL, {**filters, direction: ids}, _STATEMENT_FILTERS, _PAGE, _MAX_PAGES
            )
            complete = complete and exhausted
            for obj in objects:
                if (statement_id := integer(obj.get("id"))) is not None:
                    records[statement_id] = obj

        posted = await self._event_times(list(records), "posted")
        undated = [i for i in records if i not in posted]
        submitted = await self._event_times(undated, "submitted") if undated else {}
        hits = [
            _Hit(record, posted.get(i) or submitted.get(i), "posted" if i in posted else "submitted")
            for i, record in records.items()
        ]
        in_range = [hit for hit in hits if _in_range(hit.when, query)]
        in_range.sort(key=lambda hit: (hit.when or "", hit.record["id"]), reverse=True)
        return in_range[: query.limit], len(in_range) if complete else None

    async def _event_times(self, statement_ids: Sequence[int], event_type: str) -> dict[int, str]:
        """Earliest event of one type per statement."""
        times: dict[int, str] = {}
        for chunk in _chunks(statement_ids, _ID_CHUNK):
            params = {"type": event_type, "statement__in": ",".join(str(i) for i in chunk)}
            events, _ = await self._pages(EVENTS_URL, params, _EVENT_FILTERS, _EVENT_PAGE, _MAX_PAGES)
            _collect_times(events, times)
        return times

    # ---- group names -----------------------------------------------------------------

    async def _group_names(self, hits: Sequence[_Hit], catalogue: Sequence[Group]) -> dict[int, str]:
        """Names of every sender and recipient. IETF-side groups are not in the ITU catalogue and are fetched."""
        names = {group.id: group.name for group in catalogue}
        wanted = {i for hit in hits for key in ("from_groups", "to_groups") for i in _group_ids(hit.record, key)}
        for chunk in _chunks(sorted(wanted - set(names)), _ID_CHUNK):
            params = {"id__in": ",".join(str(i) for i in chunk), "limit": str(len(chunk))}
            for obj in _objects(await self._get(GROUPS_URL, params, _GROUP_FILTERS)):
                if (group := _group(obj)) is not None:
                    names[group.id] = group.name
        return names

    # ---- transport -------------------------------------------------------------------

    async def _get(self, url: str, params: dict[str, str], allowed: frozenset[str]) -> dict[str, Any]:
        unknown = set(params) - allowed
        if unknown:  # the API would silently ignore them and return unfiltered data
            raise ValueError(f"filter not in the whitelist: {sorted(unknown)}")
        body = await self._http.get_json(url, params)
        if not isinstance(body, dict) or not isinstance(body.get("objects"), list):
            raise unexpected_shape(DATATRACKER_HOST)
        return body

    async def _pages(
        self, url: str, params: dict[str, str], allowed: frozenset[str], size: int, max_pages: int
    ) -> tuple[list[dict[str, Any]], bool]:
        """Rows of up to `max_pages` pages, and whether that was all of them.

        Offsets are computed here. The `next` link in the answer is only tested for presence, never followed.
        """
        rows: list[dict[str, Any]] = []
        for page in range(max_pages):
            body = await self._get(url, {**params, "limit": str(size), "offset": str(page * size)}, allowed)
            rows.extend(_objects(body))
            if not _has_next(body):
                return rows, True
        return rows, False


# --------------------------------------------------------------------------------------
# Parsing
# --------------------------------------------------------------------------------------


def _objects(body: dict[str, Any]) -> list[dict[str, Any]]:
    return dicts(body.get("objects"))


def _has_next(body: dict[str, Any]) -> bool:
    meta = body.get("meta")
    return isinstance(meta, dict) and bool(meta.get("next"))


def _chunks(items: Sequence[int], size: int) -> list[Sequence[int]]:
    return [items[i : i + size] for i in range(0, len(items), size)]


def _uri_tail(uri: Any) -> str | None:
    """Last path segment of a resource URI: `/api/v1/name/liaisonstatementpurposename/action/` gives `action`."""
    value = text(uri)
    return value.rstrip("/").rsplit("/", 1)[-1] if value else None


def _uri_id(uri: Any) -> int | None:
    return integer(_uri_tail(uri))


def _group_ids(record: dict[str, Any], key: str) -> list[int]:
    uris = record.get(key)
    return [i for uri in uris if (i := _uri_id(uri)) is not None] if isinstance(uris, list) else []


def _utc(value: Any) -> str | None:
    """Normalize an event time to `YYYY-MM-DDTHH:MM:SSZ` in UTC, or None when it is not a timestamp."""
    raw = text(value)
    if raw is None:
        return None
    try:
        moment = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    return moment.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _collect_times(events: Sequence[dict[str, Any]], times: dict[int, str]) -> None:
    """Record the earliest time per statement. Join duplicates collapse because the key is the statement id."""
    for event in events:
        statement_id, when = _uri_id(event.get("statement")), _utc(event.get("time"))
        if statement_id is not None and when is not None:
            times[statement_id] = min(when, times.get(statement_id, when))


def _group(obj: dict[str, Any]) -> Group | None:
    group_id, acronym = integer(obj.get("id")), text(obj.get("acronym"))
    if group_id is None or acronym is None:
        return None
    return Group(id=group_id, acronym=acronym.casefold(), name=text(obj.get("name")) or acronym)


def _statement(hit: _Hit, names: dict[int, str]) -> Statement:
    """Keep the public descriptive fields only. Bodies and the six contact fields are left behind."""
    record = hit.record
    tags = record.get("tags")
    return Statement(
        id=record["id"],
        title=" ".join((text(record.get("title")) or "(no title)").split()),
        from_groups=tuple(names.get(i, f"group {i}") for i in _group_ids(record, "from_groups")),
        to_groups=tuple(names.get(i, f"group {i}") for i in _group_ids(record, "to_groups")),
        posted_utc=hit.when,
        date_from=hit.date_from if hit.when else "none",
        deadline=text(record.get("deadline")),
        purpose=_uri_tail(record.get("purpose")),
        tags=tuple(tag for uri in tags if (tag := _uri_tail(uri))) if isinstance(tags, list) else (),
        state=_uri_tail(record.get("state")),
    )


def _purpose_filter(query: LiaisonQuery, prefix: str) -> dict[str, str]:
    if query.action_required is None:
        return {}
    if query.action_required:
        return {f"{prefix}purpose": "action"}
    return {f"{prefix}purpose__in": _NOT_ACTION}


def _in_range(when: str | None, query: LiaisonQuery) -> bool:
    if query.since is None and query.until is None:
        return True
    if when is None:
        return False
    day = when[:10]
    return (query.since is None or day >= query.since.isoformat()) and (
        query.until is None or day <= query.until.isoformat()
    )
