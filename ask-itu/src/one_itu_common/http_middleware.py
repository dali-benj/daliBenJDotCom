"""Small pure-ASGI middlewares shared by the MCP server and the web app.

* StripPrefixMiddleware : lets an app answer under `/portfolio/ask-itu/...` as well as `/...`, so it
                          works whether or not the reverse proxy strips the prefix (REQ-CM-001).
* RateLimitMiddleware   : per-IP sliding-window limit, HTTP 429 with Retry-After (REQ-QA-004).
* SecurityHeadersMiddleware : HSTS, nosniff, Referrer-Policy, frame and CSP headers (REQ-SC-003).

Pure ASGI (no BaseHTTPMiddleware) so that streaming responses are never buffered.
"""

from __future__ import annotations

import ipaddress
import json
import time
from collections import deque
from collections.abc import Callable, Iterable

Scope = dict
Receive = Callable
Send = Callable


class StripPrefixMiddleware:
    def __init__(self, app, prefix: str) -> None:
        self.app = app
        self.prefix = prefix.rstrip("/")

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] in ("http", "websocket") and self.prefix:
            path: str = scope.get("path", "")
            if path == self.prefix or path.startswith(self.prefix + "/"):
                scope = dict(scope)
                scope["path"] = path[len(self.prefix):] or "/"
                raw = scope.get("raw_path")
                if isinstance(raw, bytes):
                    prefix_b = self.prefix.encode()
                    if raw.startswith(prefix_b):
                        scope["raw_path"] = raw[len(prefix_b):] or b"/"
        await self.app(scope, receive, send)


def normalise_ip(raw: str) -> str | None:
    """A canonical rate-limit key for one address, or None when `raw` is not an IP address.

    IPv6 addresses are keyed on their /64, because one subscriber usually holds a whole /64.
    """
    text = raw.strip().strip("[]")
    if text.count(":") == 1 and "." in text:  # "203.0.113.9:51234"
        text = text.split(":")[0]
    try:
        ip = ipaddress.ip_address(text)
    except ValueError:
        return None
    if ip.version == 6:
        if ip.ipv4_mapped is not None:
            return str(ip.ipv4_mapped)
        return str(ipaddress.ip_network((int(ip) >> 64 << 64, 64)).network_address) + "/64"
    return str(ip)


def client_ip(scope: Scope) -> tuple[str, bool]:
    """(rate-limit key, came_through_proxy). The proxy sets X-Forwarded-For; direct in-network callers do not.

    The LAST entry of X-Forwarded-For is used: it is the one written by the reverse proxy in front
    of this app, whether that proxy overwrites the header or appends to it. Earlier entries are
    chosen by the client and must not pick the key. Behind a second trusted proxy (a CDN), configure
    the first proxy to pass the real client address as its own entry.
    """
    forwarded = None
    for name, value in scope.get("headers") or []:
        if name == b"x-forwarded-for":
            forwarded = value.decode("latin-1")  # a repeated header: the last one wins
    client = scope.get("client")
    peer = (normalise_ip(client[0]) or "unknown") if client else "unknown"
    if forwarded:
        return normalise_ip(forwarded.split(",")[-1]) or peer, True
    return peer, False


class SlidingWindowLimiter:
    """At most `limit` events per `window_s` seconds per key. In-memory; one process, bounded key count."""

    def __init__(self, limit: int, window_s: float = 60.0, max_keys: int = 10_000) -> None:
        self.limit = limit
        self.window_s = window_s
        self.max_keys = max_keys
        self._hits: dict[str, deque[float]] = {}

    def check(self, key: str, now: float | None = None) -> tuple[bool, int]:
        """Returns (allowed, retry_after_seconds)."""
        now = time.monotonic() if now is None else now
        hits = self._hits.get(key)
        if hits is None:
            if len(self._hits) >= self.max_keys:
                self._evict(now)
            hits = self._hits[key] = deque()
        cutoff = now - self.window_s
        while hits and hits[0] <= cutoff:
            hits.popleft()
        if len(hits) >= self.limit:
            return False, max(1, int(hits[0] + self.window_s - now) + 1)
        hits.append(now)
        return True, 0

    def _evict(self, now: float) -> None:
        cutoff = now - self.window_s
        for key in [k for k, v in self._hits.items() if not v or v[-1] <= cutoff]:
            del self._hits[key]
        if len(self._hits) >= self.max_keys:  # under attack from many addresses: drop the oldest half
            for key in list(self._hits)[: self.max_keys // 2]:
                del self._hits[key]


class RateLimitMiddleware:
    """Limits requests whose path starts with one of `paths`.

    Only requests that arrived through the reverse proxy (they carry X-Forwarded-For) are limited.
    Container ports are bound to 127.0.0.1, so a request without that header comes from the same
    host: the web app calling the MCP server, a health probe, or the operator.
    """

    def __init__(
        self,
        app,
        *,
        limit: int,
        paths: Iterable[str],
        methods: Iterable[str] = ("POST",),
        window_s: float = 60.0,
        limit_direct_clients: bool = False,
        code: str = "RATE_LIMITED",
        message: str | None = None,
    ) -> None:
        self.app = app
        self.limiter = SlidingWindowLimiter(limit, window_s)
        self.code = code
        # A fixed `message` replaces the default one, which states the limit and the window.
        self.message = message or f"Too many requests. Limit: {limit} per {int(window_s)} s per address."
        self.paths = tuple(paths)
        self.methods = frozenset(m.upper() for m in methods)
        self.limit_direct_clients = limit_direct_clients

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if (
            scope["type"] == "http"
            and scope.get("method", "").upper() in self.methods
            and scope.get("path", "").startswith(self.paths)
        ):
            ip, proxied = client_ip(scope)
            if proxied or self.limit_direct_clients:
                allowed, retry_after = self.limiter.check(ip)
                if not allowed:
                    body = json.dumps(
                        {
                            "error": {
                                "code": self.code,
                                "message": self.message,
                                "retry_after_s": retry_after,
                            }
                        }
                    ).encode()
                    await send(
                        {
                            "type": "http.response.start",
                            "status": 429,
                            "headers": [
                                (b"content-type", b"application/json"),
                                (b"retry-after", str(retry_after).encode()),
                                (b"content-length", str(len(body)).encode()),
                            ],
                        }
                    )
                    await send({"type": "http.response.body", "body": body})
                    return
        await self.app(scope, receive, send)


DEFAULT_CSP = (
    "default-src 'self'; connect-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; "
    "font-src 'self'; script-src 'self'; object-src 'none'; base-uri 'self'; form-action 'self'; "
    "frame-ancestors 'none'"
)


class SecurityHeadersMiddleware:
    """Adds the REQ-SC-003 headers to every response. The reverse proxy sets them too; this is the second layer."""

    def __init__(self, app, *, csp: str | None = DEFAULT_CSP) -> None:
        self.app = app
        headers = [
            (b"strict-transport-security", b"max-age=31536000"),
            (b"x-content-type-options", b"nosniff"),
            (b"referrer-policy", b"strict-origin-when-cross-origin"),
            (b"x-frame-options", b"DENY"),
        ]
        if csp:
            headers.append((b"content-security-policy", csp.encode()))
        self.headers = headers

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def send_with_headers(message):
            if message["type"] == "http.response.start":
                existing = {name for name, _ in message.get("headers", [])}
                message = dict(message)
                message["headers"] = list(message.get("headers", [])) + [
                    (name, value) for name, value in self.headers if name not in existing
                ]
            await send(message)

        await self.app(scope, receive, send_with_headers)
