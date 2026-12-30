"""Facts about the MCP server's corpus, read through the server's public interfaces only (SAD ADR-004).

The web app has no access to corpus.db. What `GET api/config` and `GET health` show comes from:

* the MCP server's `GET /health` (footnote count, build time, read-only check), over HTTP on the
  host of MCP_URL;
* two MCP tool calls whose results state the corpus boundary: the Article 5 slice and edition
  (`lookup_rr_article_allocation`) and the list of parsed Recommendations, which the standards tools
  return when asked for a document they do not hold.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Awaitable, Callable
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import httpx

from .mcp_gateway import McpUnavailable, ToolGateway

logger = logging.getLogger("one_itu.web.corpus")

HealthFetcher = Callable[[], Awaitable[dict[str, Any] | None]]

_SESSION = "web-app:corpus-info"
_BOUNDARY_PROBE = "corpus boundary"  # not a document id: the tool answers NOT_FOUND with its boundary block
_TTL_S = 600.0


def mcp_health_url(mcp_url: str) -> str:
    parts = urlsplit(mcp_url)
    return urlunsplit((parts.scheme, parts.netloc, "/health", "", ""))


def http_health_fetcher(mcp_url: str, client: httpx.AsyncClient) -> HealthFetcher:
    url = mcp_health_url(mcp_url)

    async def fetch() -> dict[str, Any] | None:
        try:
            response = await client.get(url, timeout=3.0)
            body = response.json()
        except (httpx.HTTPError, ValueError):
            return None
        return body if isinstance(body, dict) else None

    return fetch


class CorpusInfo:
    def __init__(self, gateway: ToolGateway, fetch_health: HealthFetcher, *, ttl_s: float = _TTL_S) -> None:
        self._gateway = gateway
        self._fetch_health = fetch_health
        self._ttl_s = ttl_s
        self._cached: dict[str, Any] | None = None
        self._expires = 0.0

    async def mcp_corpus_health(self) -> dict[str, Any] | None:
        """The `corpus` block of the MCP server's /health, or None when the server does not answer."""
        health = await self._fetch_health()
        corpus = (health or {}).get("corpus")
        return corpus if isinstance(corpus, dict) else None

    async def summary(self) -> dict[str, Any] | None:
        """The `corpus` block of GET api/config, cached for ten minutes. None while the MCP server is down."""
        if self._cached is not None and time.monotonic() < self._expires:
            return self._cached
        try:
            summary = await self._read()
        except (McpUnavailable, KeyError, TypeError, ValueError):
            logger.warning("corpus summary is not available from the MCP server")
            return None
        self._cached, self._expires = summary, time.monotonic() + self._ttl_s
        return summary

    async def _read(self) -> dict[str, Any]:
        health = await self.mcp_corpus_health()
        if health is None:
            raise McpUnavailable("MCP /health did not answer")
        allocation = await self._gateway.call_tool("lookup_rr_article_allocation", {"freq_start_mhz": 3500}, session_id=_SESSION)
        standards = await self._gateway.call_tool("trace_normative_refs", {"doc_id": _BOUNDARY_PROBE}, session_id=_SESSION)
        rr = allocation.envelope["data"]["corpus_boundary"]
        recs = standards.envelope["data"]["corpus_boundary"]
        return {
            "rr_edition": str(rr["edition"]),
            "rr_slice": {"start_mhz": rr["start_mhz"], "end_mhz": rr["end_mhz"]},
            "rr_footnotes": int(health["rr_footnotes"]),
            "recommendations": len(recs["ingested_recommendations"]),
            "status_checked_utc": str(recs["status_checked_utc"]),
            "built_utc": str(health["built_utc"]),
        }
