"""Process-wide runtime state of the MCP server: settings, corpus.db, runtime.db, shutdown hooks.

One instance per process, created lazily, shared by all three suites. It is deliberately not tied
to the SDK lifespan: the SDK re-runs a lifespan for every in-memory client, and the corpus and the
citation graph must load once.
"""

from __future__ import annotations

import logging
import os
import sqlite3
from collections.abc import Awaitable, Callable
from typing import Any

from one_itu_common.config import Settings, get_settings
from one_itu_common.db import RuntimeDB, corpus_meta, fallback_runtime_db_path, open_corpus

from .governance import GatewayError, Provenance, utc_now

logger = logging.getLogger("one_itu.runtime")


class Runtime:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._corpus: sqlite3.Connection | None = None
        self._corpus_error: str | None = None
        self._corpus_meta: dict[str, str] | None = None
        self._runtime_db: RuntimeDB | None = None
        self._runtime_db_failed = False
        self._close_hooks: list[Callable[[], Awaitable[None]]] = []
        self.cache: dict[str, Any] = {}  # per-process objects owned by the suites (graph, http client ...)

    # ---- corpus.db (read-only) -------------------------------------------------------

    @property
    def corpus(self) -> sqlite3.Connection:
        """Read-only connection to corpus.db. Raises GatewayError(CORPUS_UNAVAILABLE) if it cannot be opened."""
        if self._corpus is None:
            try:
                self._corpus = open_corpus(self.settings.corpus_db)
                self._corpus_error = None
            except (FileNotFoundError, sqlite3.Error) as exc:
                self._corpus_error = str(exc)
                logger.error("corpus.db unavailable: %s", exc)
                raise GatewayError(
                    "CORPUS_UNAVAILABLE",
                    "The local corpus database is not available on this server.",
                    hint="The operator must build it with the ingestion CLI (see README).",
                    status_code=503,
                    provenance=Provenance(
                        source_system="ONE_ITU_GATEWAY",
                        document_or_endpoint="corpus.db",
                        edition_or_fetched_utc=utc_now(),
                        cache_status="LOCAL_CORPUS",
                        verification_status="NOT_FOUND",
                    ),
                ) from exc
        return self._corpus

    @property
    def corpus_meta(self) -> dict[str, str]:
        """Key/value facts written by the ingestion CLI: editions, slice bounds, build time, counts."""
        if self._corpus_meta is None:
            self._corpus_meta = corpus_meta(self.corpus)
        return self._corpus_meta

    def corpus_health(self) -> dict[str, Any]:
        """Used by /health: confirms the corpus opens, answers a query, and refuses writes (REQ-QA-002)."""
        try:
            conn = self.corpus
            footnotes = conn.execute("SELECT count(*) FROM rr_footnotes").fetchone()[0]
            nodes = conn.execute("SELECT count(*) FROM standards_nodes").fetchone()[0]
            edges = conn.execute("SELECT count(*) FROM citation_edges").fetchone()[0]
        except GatewayError:
            return {"ok": False, "error": "corpus.db is missing or unreadable"}
        except sqlite3.Error:
            return {"ok": False, "error": "corpus.db failed a read query"}
        read_only = False
        try:
            conn.execute("CREATE TABLE _write_probe (x)")
            conn.execute("DROP TABLE _write_probe")  # only reached if the mount is wrongly writable
        except sqlite3.Error:
            read_only = True
        return {
            "ok": read_only,
            "read_only": read_only,                                        # SQLite refuses writes (mode=ro, immutable)
            "file_writable": os.access(self.settings.corpus_db, os.W_OK),  # False when the volume is mounted :ro
            "rr_footnotes": footnotes,
            "standards_nodes": nodes,
            "citation_edges": edges,
            "built_utc": self.corpus_meta.get("built_utc"),
        }

    # ---- runtime.db (writable, WAL) --------------------------------------------------

    @property
    def runtime_db(self) -> RuntimeDB | None:
        """Writable runtime.db, or None when no writable location exists (cache and audit are then skipped).

        Falls back from the configured path to the system temp folder so that `python -m mcp_server`
        works on a workstation with a read-only checkout (REQ-QA-009).
        """
        if self._runtime_db is None and not self._runtime_db_failed:
            candidates = [self.settings.runtime_db, fallback_runtime_db_path()]
            for path in candidates:
                try:
                    self._runtime_db = RuntimeDB(path)
                    if path != self.settings.runtime_db:
                        logger.warning("runtime.db not writable at %s; using %s", self.settings.runtime_db, path)
                    break
                except (OSError, sqlite3.Error) as exc:
                    logger.warning("cannot open runtime.db at %s: %s", path, exc)
            else:
                self._runtime_db_failed = True
        return self._runtime_db

    # ---- shutdown --------------------------------------------------------------------

    def on_close(self, hook: Callable[[], Awaitable[None]]) -> None:
        self._close_hooks.append(hook)

    async def aclose(self) -> None:
        for hook in reversed(self._close_hooks):
            try:
                await hook()
            except Exception:
                logger.exception("close hook failed")
        self._close_hooks.clear()
        self.cache.clear()
        if self._corpus is not None:
            self._corpus.close()
            self._corpus = None
        if self._runtime_db is not None:
            self._runtime_db.close()
            self._runtime_db = None


_runtime: Runtime | None = None


def get_runtime() -> Runtime:
    global _runtime
    if _runtime is None:
        _runtime = Runtime()
    return _runtime


def set_runtime(runtime: Runtime | None) -> None:
    """Tests install a Runtime that points at temporary databases, or None to reset."""
    global _runtime
    _runtime = runtime
