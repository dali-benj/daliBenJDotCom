"""API cache tests: TTL, CACHE_HIT without a request, stale fallback, pruning (REQ-FN-106, SAD VC-04.2)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from mcp_server.upstream.cache import ApiCache, CacheMiss, cache_key
from mcp_server.upstream.http import UpstreamError
from one_itu_common.db import RuntimeDB

pytestmark = pytest.mark.anyio

START = datetime(2026, 12, 29, 12, 0, 0, tzinfo=UTC)
ARGS = {"source": "WB_DATA360_ITU_DH", "endpoint": "/data360/data", "params": {"INDICATOR": ["IT_NET_USER"]}, "ttl_s": 3600}


class Clock:
    def __init__(self) -> None:
        self.now = START

    def __call__(self) -> datetime:
        return self.now

    def advance(self, **delta: float) -> None:
        self.now += timedelta(**delta)


class Upstream:
    """Counts fetches; fails with `error` when it is set."""

    def __init__(self) -> None:
        self.calls = 0
        self.error: UpstreamError | None = None

    async def fetch(self) -> dict[str, int]:
        self.calls += 1
        if self.error is not None:
            raise self.error
        return {"answer": self.calls}


@pytest.fixture
def db(tmp_path: Path) -> RuntimeDB:
    database = RuntimeDB(tmp_path / "runtime.db")
    yield database
    database.close()


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def cache(db: RuntimeDB, clock: Clock) -> ApiCache:
    return ApiCache(db, stale_retention_days=7, clock=clock)


def test_key_is_sha256_and_ignores_parameter_order():
    one = cache_key("S", "/e", {"a": 1, "b": ["x", "y"]})
    assert len(one) == 64 and int(one, 16) >= 0
    assert one == cache_key("S", "/e", {"b": ["x", "y"], "a": 1})
    assert one != cache_key("S", "/e", {"a": 1, "b": ["y", "x"]})
    assert one != cache_key("T", "/e", {"a": 1, "b": ["x", "y"]})
    assert one != cache_key("S", "/f", {"a": 1, "b": ["x", "y"]})


async def test_first_call_is_live_and_second_is_a_cache_hit_without_a_fetch(cache: ApiCache, clock: Clock):
    upstream = Upstream()
    first = await cache.through(**ARGS, fetch=upstream.fetch)
    clock.advance(minutes=59)
    second = await cache.through(**ARGS, fetch=upstream.fetch)
    assert (first.status, first.payload, first.fetched_utc) == ("LIVE", {"answer": 1}, "2026-12-29T12:00:00Z")
    assert (second.status, second.payload, second.fetched_utc) == ("CACHE_HIT", {"answer": 1}, "2026-12-29T12:00:00Z")
    assert upstream.calls == 1


async def test_entry_is_fetched_again_when_its_ttl_has_passed(cache: ApiCache, clock: Clock):
    upstream = Upstream()
    await cache.through(**ARGS, fetch=upstream.fetch)
    clock.advance(seconds=3600)
    again = await cache.through(**ARGS, fetch=upstream.fetch)
    assert (again.status, again.payload, again.fetched_utc) == ("LIVE", {"answer": 2}, "2026-12-29T13:00:00Z")
    assert upstream.calls == 2


async def test_different_parameters_do_not_share_an_entry(cache: ApiCache):
    upstream = Upstream()
    await cache.through(**ARGS, fetch=upstream.fetch)
    other = await cache.through(**{**ARGS, "params": {"INDICATOR": ["MOB_COV_5G"]}}, fetch=upstream.fetch)
    assert other.status == "LIVE" and upstream.calls == 2


async def test_failure_with_an_expired_entry_serves_it_as_stale_with_its_fetch_time(cache: ApiCache, clock: Clock):
    upstream = Upstream()
    await cache.through(**ARGS, fetch=upstream.fetch)
    clock.advance(hours=2)
    upstream.error = UpstreamError("server_error", "data360api.worldbank.org", status=500)
    stale = await cache.through(**ARGS, fetch=upstream.fetch)
    assert (stale.status, stale.payload, stale.fetched_utc) == ("STALE_FALLBACK", {"answer": 1}, "2026-12-29T12:00:00Z")
    assert stale.failure is upstream.error


async def test_stale_entry_is_replaced_when_the_upstream_recovers(cache: ApiCache, clock: Clock):
    upstream = Upstream()
    await cache.through(**ARGS, fetch=upstream.fetch)
    clock.advance(hours=2)
    upstream.error = UpstreamError("timeout", "data360api.worldbank.org")
    await cache.through(**ARGS, fetch=upstream.fetch)
    upstream.error = None
    fresh = await cache.through(**ARGS, fetch=upstream.fetch)
    assert (fresh.status, fresh.payload) == ("LIVE", {"answer": 3})


async def test_failure_without_an_entry_propagates(cache: ApiCache):
    upstream = Upstream()
    upstream.error = UpstreamError("refused", "api.datahub.itu.int", status=403)
    with pytest.raises(UpstreamError):
        await cache.through(**ARGS, fetch=upstream.fetch)


async def test_fetch_only_never_serves_an_expired_entry(cache: ApiCache, clock: Clock):
    upstream = Upstream()
    await cache.through(**ARGS, fetch=upstream.fetch)
    clock.advance(hours=2)
    upstream.error = UpstreamError("refused", "api.datahub.itu.int", status=403)
    with pytest.raises(UpstreamError):
        await cache.through(**ARGS, fetch=upstream.fetch, policy="fetch_only")


async def test_cached_only_never_calls_upstream(cache: ApiCache, clock: Clock):
    upstream = Upstream()
    with pytest.raises(CacheMiss):
        await cache.through(**ARGS, fetch=upstream.fetch, policy="cached_only")
    assert upstream.calls == 0
    await cache.through(**ARGS, fetch=upstream.fetch)
    hit = await cache.through(**ARGS, fetch=upstream.fetch, policy="cached_only")
    clock.advance(hours=2)
    expired = await cache.through(**ARGS, fetch=upstream.fetch, policy="cached_only")
    assert (hit.status, expired.status, upstream.calls) == ("CACHE_HIT", "STALE_FALLBACK", 1)


async def test_expired_entries_are_deleted_after_the_retention_period(cache: ApiCache, clock: Clock, db: RuntimeDB):
    upstream = Upstream()
    await cache.through(**ARGS, fetch=upstream.fetch)  # expires 13:00 on day 0
    clock.advance(days=7, minutes=30)
    cache.prune()
    assert db.query_one("SELECT count(*) FROM api_cache")[0] == 1  # expired 6 d 23.5 h ago: kept for stale fallback
    clock.advance(hours=1)
    cache.prune()
    assert db.query_one("SELECT count(*) FROM api_cache")[0] == 0


async def test_a_write_prunes_old_entries(db: RuntimeDB, clock: Clock):
    upstream = Upstream()
    await ApiCache(db, stale_retention_days=7, clock=clock).through(**ARGS, fetch=upstream.fetch)
    clock.advance(days=30)
    later = ApiCache(db, stale_retention_days=7, clock=clock)  # a new process: its first write prunes
    await later.through(**{**ARGS, "params": {"other": 1}}, fetch=upstream.fetch)
    assert db.query_one("SELECT count(*) FROM api_cache")[0] == 1


async def test_row_stores_the_source_system_and_utc_stamps(cache: ApiCache, db: RuntimeDB):
    await cache.through(**ARGS, fetch=Upstream().fetch)
    row = db.query_one("SELECT cache_key, source_system, payload_json, fetched_at_utc, expires_at_utc FROM api_cache")
    assert row["cache_key"] == cache_key(ARGS["source"], ARGS["endpoint"], ARGS["params"])
    assert (row["source_system"], row["payload_json"]) == ("WB_DATA360_ITU_DH", '{"answer":1}')
    assert (row["fetched_at_utc"], row["expires_at_utc"]) == ("2026-12-29T12:00:00Z", "2026-12-29T13:00:00Z")


async def test_without_a_database_every_call_is_live(clock: Clock):
    cache, upstream = ApiCache(None, stale_retention_days=7, clock=clock), Upstream()
    results = [await cache.through(**ARGS, fetch=upstream.fetch) for _ in range(2)]
    assert [r.status for r in results] == ["LIVE", "LIVE"] and upstream.calls == 2
    cache.prune()


async def test_unreadable_entry_is_treated_as_a_miss(cache: ApiCache, db: RuntimeDB):
    upstream = Upstream()
    await cache.through(**ARGS, fetch=upstream.fetch)
    db.execute("UPDATE api_cache SET payload_json = ?", ("{not json",))
    again = await cache.through(**ARGS, fetch=upstream.fetch)
    assert (again.status, again.payload) == ("LIVE", {"answer": 2})


# ---- size limits added after the security audit ------------------------------------------------


async def test_cache_evicts_the_oldest_entries_over_the_size_limit(tmp_path):
    from datetime import UTC, datetime, timedelta

    from mcp_server.upstream.cache import ApiCache
    from one_itu_common.db import RuntimeDB

    db = RuntimeDB(tmp_path / "runtime.db")
    now = [datetime(2026, 1, 1, tzinfo=UTC)]
    cache = ApiCache(db, stale_retention_days=7, clock=lambda: now[0], max_bytes=50_000, max_entry_bytes=5_000)

    async def fetch_small():
        return {"blob": "x" * 1_000}

    for i in range(200):  # 200 KB requested, 50 KB allowed
        now[0] += timedelta(seconds=1)
        await cache.through(source="T", endpoint="e", params={"i": i}, ttl_s=3600, fetch=fetch_small)
    cache.enforce_size_limit()
    assert cache.total_bytes() <= 50_000
    newest = await cache.through(source="T", endpoint="e", params={"i": 199}, ttl_s=3600, fetch=fetch_small)
    assert newest.status == "CACHE_HIT"

    async def fetch_big():
        return {"blob": "x" * 10_000}

    await cache.through(source="T", endpoint="big", params={}, ttl_s=3600, fetch=fetch_big)
    again = await cache.through(source="T", endpoint="big", params={}, ttl_s=3600, fetch=fetch_big)
    assert again.status == "LIVE"  # over the entry limit: served, never stored
    db.close()


async def test_upstream_budget_refuses_requests_over_the_per_minute_ceiling(monkeypatch):
    import httpx
    import pytest

    from mcp_server.upstream.http import UpstreamClient, UpstreamError
    from one_itu_common.config import load_settings

    monkeypatch.setenv("ONE_ITU_UPSTREAM_REQUESTS_PER_MINUTE", "3")
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json={"ok": True}))
    client = UpstreamClient(load_settings(), frozenset({"datatracker.ietf.org"}), transport=transport)
    try:
        for _ in range(3):
            assert await client.get_json("https://datatracker.ietf.org/api/v1/") == {"ok": True}
        with pytest.raises(UpstreamError) as caught:
            await client.get_json("https://datatracker.ietf.org/api/v1/")
        assert caught.value.kind == "budget_exhausted"
    finally:
        await client.aclose()
