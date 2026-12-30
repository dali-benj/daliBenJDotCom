"""TTL cache for upstream answers in runtime.db, with stale fallback (REQ-FN-106, SAD VC-04.2, ADR-007).

`ApiCache.through()` is the one read path of Suite A:

* an entry younger than its TTL is returned as `CACHE_HIT` and no request is made;
* otherwise `fetch()` runs. Its result is stored and returned as `LIVE`;
* if `fetch()` raises `UpstreamError` and an expired entry exists, that entry is returned as
  `STALE_FALLBACK`, together with the failure;
* if there is no entry either, the `UpstreamError` propagates and the tool reports
  `UPSTREAM_UNAVAILABLE`.

Callers store payloads they have already validated and reduced to plain JSON, so a broken upstream
answer never replaces a good entry. Expired entries are kept for `stale_retention_days` and then
deleted. Without a writable runtime.db the cache is skipped and every call is `LIVE`.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import sqlite3
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, Generic, Literal, TypeVar

from one_itu_common.db import RuntimeDB

from .http import UpstreamError

logger = logging.getLogger("one_itu.upstream.cache")

ServedAs = Literal["LIVE", "CACHE_HIT", "STALE_FALLBACK"]
# fetch_or_stale: the normal path. fetch_only: never serve an expired entry (used when another
# source can still be tried). cached_only: never call upstream (last resort after all sources failed).
Policy = Literal["fetch_or_stale", "fetch_only", "cached_only"]

T = TypeVar("T")

_STAMP = "%Y-%m-%dT%H:%M:%SZ"
_PRUNE_EVERY_S = 3600.0
# Size limits of the api_cache table (payload bytes). Without them a client that varies its
# arguments could fill the disk of the host, because rows are otherwise kept until TTL + retention.
DEFAULT_MAX_BYTES = 64 * 1024 * 1024
DEFAULT_MAX_ENTRY_BYTES = 1024 * 1024
_SIZE_CHECK_EVERY_WRITES = 20


class CacheMiss(Exception):
    """`cached_only` found no entry."""


@dataclass(frozen=True)
class CacheResult:
    payload: Any
    status: ServedAs
    fetched_utc: str
    failure: UpstreamError | None = None  # set with STALE_FALLBACK: why the live request failed


@dataclass(frozen=True)
class Fetched(Generic[T]):
    """A typed upstream answer plus how it was obtained. This is what the upstream clients return."""

    value: T
    status: ServedAs
    fetched_utc: str
    endpoint: str                         # for provenance, e.g. "GET https://..."
    failure: UpstreamError | None = None  # set with STALE_FALLBACK: why the live request failed
    url: str | None = None                # link a reader can open to check the answer (GET requests only)


@dataclass(frozen=True)
class _Entry:
    payload: Any
    fetched_utc: str
    expires_utc: str


def cache_key(source: str, endpoint: str, params: dict[str, Any]) -> str:
    """SHA-256 over the source system, the endpoint and the parameters in a canonical order."""
    canonical = json.dumps([source, endpoint, params], sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode()).hexdigest()


class ApiCache:
    def __init__(
        self,
        db: RuntimeDB | None,
        *,
        stale_retention_days: int,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
        max_bytes: int | None = None,
        max_entry_bytes: int = DEFAULT_MAX_ENTRY_BYTES,
    ) -> None:
        self.db = db
        self.max_bytes = max_bytes or int(os.environ.get("ONE_ITU_CACHE_MAX_BYTES") or DEFAULT_MAX_BYTES)
        self.max_entry_bytes = max_entry_bytes
        self._writes = 0
        self.stale_retention_days = stale_retention_days
        self.clock = clock
        self._last_prune = 0.0

    async def through(
        self,
        *,
        source: str,
        endpoint: str,
        params: dict[str, Any],
        ttl_s: int,
        fetch: Callable[[], Awaitable[Any]],
        policy: Policy = "fetch_or_stale",
    ) -> CacheResult:
        key = cache_key(source, endpoint, params)
        now = self.clock()
        entry = self._read(key)
        if entry is not None and entry.expires_utc > now.strftime(_STAMP):
            return CacheResult(entry.payload, "CACHE_HIT", entry.fetched_utc)
        if policy == "cached_only":
            if entry is None:
                raise CacheMiss(key)
            return CacheResult(entry.payload, "STALE_FALLBACK", entry.fetched_utc)
        try:
            payload = await fetch()
        except UpstreamError as exc:
            if entry is None or policy == "fetch_only":
                raise
            logger.warning("serving stale %s entry fetched %s: %s", source, entry.fetched_utc, exc)
            return CacheResult(entry.payload, "STALE_FALLBACK", entry.fetched_utc, failure=exc)
        fetched = self.clock()
        self._write(key, source, payload, fetched, ttl_s)
        return CacheResult(payload, "LIVE", fetched.strftime(_STAMP))

    # ---- storage ---------------------------------------------------------------------

    def _read(self, key: str) -> _Entry | None:
        if self.db is None:
            return None
        try:
            row = self.db.query_one(
                "SELECT payload_json, fetched_at_utc, expires_at_utc FROM api_cache WHERE cache_key = ?", (key,)
            )
            if row is None:
                return None
            return _Entry(json.loads(row["payload_json"]), row["fetched_at_utc"], row["expires_at_utc"])
        except (sqlite3.Error, ValueError):  # a cache problem must never fail a tool call
            logger.exception("api_cache read failed")
            return None

    def _write(self, key: str, source: str, payload: Any, fetched: datetime, ttl_s: int) -> None:
        if self.db is None:
            return
        try:
            payload_json = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
            if len(payload_json) > self.max_entry_bytes:
                logger.warning("api_cache entry of %d bytes from %s not stored (over the entry limit)", len(payload_json), source)
                return
            self.db.execute(
                "INSERT OR REPLACE INTO api_cache (cache_key, source_system, payload_json, fetched_at_utc,"
                " expires_at_utc) VALUES (?, ?, ?, ?, ?)",
                (
                    key,
                    source,
                    payload_json,
                    fetched.strftime(_STAMP),
                    (fetched + timedelta(seconds=ttl_s)).strftime(_STAMP),
                ),
            )
            self._maybe_prune(fetched)
            self._writes += 1
            if self._writes % _SIZE_CHECK_EVERY_WRITES == 0:
                self.enforce_size_limit()
        except (sqlite3.Error, TypeError, ValueError):
            logger.exception("api_cache write failed")

    def _maybe_prune(self, now: datetime) -> None:
        tick = time.monotonic()
        if self._last_prune and tick - self._last_prune < _PRUNE_EVERY_S:
            return
        self._last_prune = tick
        self.prune(now)

    def prune(self, now: datetime | None = None) -> None:
        """Delete entries that expired more than `stale_retention_days` ago."""
        if self.db is None:
            return
        cutoff = ((now or self.clock()) - timedelta(days=self.stale_retention_days)).strftime(_STAMP)
        self.db.execute("DELETE FROM api_cache WHERE expires_at_utc < ?", (cutoff,))
        self.enforce_size_limit()

    def total_bytes(self) -> int:
        if self.db is None:
            return 0
        row = self.db.query_one("SELECT COALESCE(SUM(LENGTH(payload_json)), 0) AS n FROM api_cache")
        return int(row["n"]) if row is not None else 0

    def enforce_size_limit(self) -> int:
        """Evict the oldest entries until the table is under 80 % of `max_bytes`. Returns the rows deleted."""
        if self.db is None:
            return 0
        deleted = 0
        try:
            if self.total_bytes() <= self.max_bytes:
                return 0
            target = int(self.max_bytes * 0.8)
            for _ in range(200):
                if self.total_bytes() <= target:
                    break
                count = self.db.query_one("SELECT COUNT(*) AS n FROM api_cache")
                rows = int(count["n"]) if count is not None else 0
                if rows == 0:
                    break
                batch = max(1, rows // 10)
                self.db.execute(
                    "DELETE FROM api_cache WHERE cache_key IN"
                    " (SELECT cache_key FROM api_cache ORDER BY fetched_at_utc ASC LIMIT ?)",
                    (batch,),
                )
                deleted += batch
            logger.warning("api_cache was over %d bytes: evicted about %d of the oldest entries", self.max_bytes, deleted)
        except sqlite3.Error:
            logger.exception("api_cache size check failed")
        return deleted
