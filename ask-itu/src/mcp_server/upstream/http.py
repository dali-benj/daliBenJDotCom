"""The only outbound HTTP path of the gateway (REQ-PF-003, REQ-QA-006, REQ-SW-001, REQ-SW-002).

Every upstream request goes through `UpstreamClient`, which

* refuses any URL that is not HTTPS on an allowlisted host. The check sits in the transport, below
  httpx, so it also covers redirects and runs before a socket is opened;
* sends the configured User-Agent and `Accept: application/json`, with one timeout per request
  (10 s by default);
* retries once, and only after an HTTP 5xx or a connection error. A request that timed out has
  already used its time budget and is not repeated;
* never trusts `Content-Type`: the body is decoded as UTF-8 (a byte order mark is dropped) and
  parsed as JSON whatever the header says;
* raises `UpstreamError` with a short, fixed description. Upstream bodies, which may be stack
  traces or HTML pages, never leave this module.

Tool code builds URLs from constants and validated values only. No tool argument is ever a URL.
"""

from __future__ import annotations

import json
import logging
import os
import time
from collections import deque
from typing import Any, Literal

import anyio
import httpx

from one_itu_common.config import ALLOWED_UPSTREAM_HOSTS, Settings

logger = logging.getLogger("one_itu.upstream")

DATAHUB_HOST = "api.datahub.itu.int"
DATATRACKER_HOST = "datatracker.ietf.org"
DATA360_HOST = "data360api.worldbank.org"

FailureKind = Literal[
    "host_not_allowed", "timeout", "network", "refused", "rate_limited", "rejected", "server_error", "unparseable",
    "budget_exhausted",
]

# Ceiling on requests this gateway sends to one upstream host per minute, whatever the callers ask
# for. It bounds the load a single abusive client can relay to ITU, the World Bank or the IETF.
DEFAULT_UPSTREAM_REQUESTS_PER_MINUTE = 90

_RETRY_DELAY_S = 0.25
_MAX_REDIRECTS = 2


class UpstreamError(Exception):
    """A sanitized upstream failure. `reason` is safe to show to a caller."""

    def __init__(self, kind: FailureKind, host: str, *, status: int | None = None) -> None:
        self.kind = kind
        self.host = host
        self.status = status
        super().__init__(f"{host}: {self.reason}")

    @property
    def reason(self) -> str:
        if self.kind == "host_not_allowed":
            return "the host is not on the outbound allowlist"
        if self.kind == "budget_exhausted":
            return "this gateway reached its own per-minute limit of requests to that host; retry in a minute"
        if self.kind == "timeout":
            return "no answer within the time limit"
        if self.kind == "network":
            return "the connection failed"
        if self.kind == "refused":
            return f"access was refused (HTTP {self.status})"
        if self.kind == "rate_limited":
            return f"the request was rate limited (HTTP {self.status})"
        if self.kind == "rejected":
            return f"the request was rejected (HTTP {self.status})"
        if self.kind == "server_error":
            return f"the server failed (HTTP {self.status})"
        return "the answer was not in the expected JSON format"


def unexpected_shape(host: str) -> UpstreamError:
    """For provider code: the body parsed as JSON but does not have the documented structure."""
    return UpstreamError("unparseable", host)


def allowed_hosts(ict_source: str) -> frozenset[str]:
    """Hosts the gateway may contact. The World Bank mirror is allowed only when the operator opted in."""
    if ict_source in ("auto", "data360"):
        return ALLOWED_UPSTREAM_HOSTS | {DATA360_HOST}
    return ALLOWED_UPSTREAM_HOSTS


class _AllowlistTransport(httpx.AsyncBaseTransport):
    """Wraps the real transport. A request to any other host fails here, before any connection."""

    def __init__(self, inner: httpx.AsyncBaseTransport, allowed: frozenset[str]) -> None:
        self._inner = inner
        self._allowed = allowed

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if request.url.scheme != "https" or request.url.host not in self._allowed:
            logger.error("blocked outbound request to host %r", request.url.host)
            raise UpstreamError("host_not_allowed", request.url.host or "unknown host")
        return await self._inner.handle_async_request(request)

    async def aclose(self) -> None:
        await self._inner.aclose()


class UpstreamClient:
    """One shared `httpx.AsyncClient` with the allowlist, timeout, retry and parsing rules above."""

    def __init__(
        self,
        settings: Settings,
        allowed: frozenset[str],
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        retry_delay_s: float = _RETRY_DELAY_S,
    ) -> None:
        self.allowed = allowed
        self._timeout_s = settings.http_timeout_s
        self._retry_delay_s = retry_delay_s
        self._budget_per_minute = int(
            os.environ.get("ONE_ITU_UPSTREAM_REQUESTS_PER_MINUTE") or DEFAULT_UPSTREAM_REQUESTS_PER_MINUTE
        )
        self._sent: dict[str, deque[float]] = {}
        self._client = httpx.AsyncClient(
            transport=_AllowlistTransport(transport or httpx.AsyncHTTPTransport(), allowed),
            timeout=httpx.Timeout(settings.http_timeout_s),
            headers={"User-Agent": settings.http_user_agent, "Accept": "application/json"},
            follow_redirects=True,  # each hop passes through the allowlist transport
            max_redirects=_MAX_REDIRECTS,
        )

    async def get_json(self, url: str, params: dict[str, str] | None = None) -> Any:
        return await self._request_json("GET", url, params=params)

    async def post_json(self, url: str, body: dict[str, Any]) -> Any:
        return await self._request_json("POST", url, json_body=body)

    async def aclose(self) -> None:
        await self._client.aclose()

    def _take_budget(self, host: str) -> None:
        """Count one outbound request to `host`, or refuse it when the last 60 s are full."""
        now = time.monotonic()
        sent = self._sent.setdefault(host, deque())
        while sent and now - sent[0] > 60.0:
            sent.popleft()
        if len(sent) >= self._budget_per_minute:
            logger.warning("upstream budget of %d requests/minute reached for %s", self._budget_per_minute, host)
            raise UpstreamError("budget_exhausted", host)
        sent.append(now)

    async def _request_json(
        self, method: str, url: str, *, params: dict[str, str] | None = None, json_body: dict[str, Any] | None = None
    ) -> Any:
        host = httpx.URL(url).host
        failure = UpstreamError("network", host)
        for attempt in (1, 2):
            self._take_budget(host)
            try:
                # httpx times each phase (connect, read ...) separately; this bounds the whole request.
                with anyio.fail_after(self._timeout_s):
                    response = await self._client.request(method, url, params=params, json=json_body)
            except UpstreamError:
                raise
            except (httpx.TimeoutException, TimeoutError) as exc:
                logger.warning("upstream %s %s timed out (%s)", method, host, type(exc).__name__)
                raise UpstreamError("timeout", host) from exc
            except httpx.HTTPError as exc:  # connection errors, too many redirects, protocol errors
                logger.warning("upstream %s %s failed (%s), attempt %d", method, host, type(exc).__name__, attempt)
                failure = UpstreamError("network", host)
            else:
                if response.status_code < 500:
                    return _parse(response, host)
                logger.warning("upstream %s %s answered HTTP %d, attempt %d", method, host, response.status_code, attempt)
                failure = UpstreamError("server_error", host, status=response.status_code)
            if attempt == 1:
                await anyio.sleep(self._retry_delay_s)
        raise failure


def _parse(response: httpx.Response, host: str) -> Any:
    """Turn a non-5xx response into parsed JSON, or into an `UpstreamError`."""
    status = response.status_code
    if status in (401, 403):
        raise UpstreamError("refused", host, status=status)
    if status == 429:
        raise UpstreamError("rate_limited", host, status=status)
    if status >= 300:
        raise UpstreamError("rejected", host, status=status)
    text = response.content.decode("utf-8-sig", errors="replace").strip()
    try:
        return json.loads(text)
    except ValueError as exc:
        logger.warning("upstream %s answered HTTP %d with a body that is not JSON (%d bytes)", host, status, len(text))
        raise UpstreamError("unparseable", host) from exc
