"""Pure-ASGI layers specific to the web app (REQ-CM-001, REQ-CM-005). No BaseHTTPMiddleware: the chat
stream must never be buffered.

* BasePathRedirectMiddleware : `/portfolio/ask-itu` -> `/portfolio/ask-itu/`, so that relative URLs in
                               the page resolve under the base path. The Location is the request
                               path plus a slash: it can never point at the site root.
* BasePathMiddleware         : removes the base path from the request path at most once. A path that
                               still starts with a base path after that gets 404. Every layer inside
                               it (CORS, rate limits, routes) therefore sees the final route path.
* ApiCorsMiddleware          : CORS for `api/*` only, one exact allowed origin.
* RootPathMiddleware         : sets the ASGI `root_path` from ROOT_PATH.
"""

from __future__ import annotations

from collections.abc import Iterable

from starlette.middleware.cors import CORSMiddleware
from starlette.types import ASGIApp, Receive, Scope, Send


class BasePathRedirectMiddleware:
    def __init__(self, app: ASGIApp, *, base_paths: Iterable[str]) -> None:
        self.app = app
        self.base_paths = frozenset(path.rstrip("/") for path in base_paths if path.strip("/"))

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http" and scope.get("path") in self.base_paths:
            query = scope.get("query_string") or b""
            location = scope["path"].encode() + b"/" + (b"?" + query if query else b"")
            await send(
                {
                    "type": "http.response.start",
                    "status": 308,
                    "headers": [(b"location", location), (b"content-length", b"0")],
                }
            )
            await send({"type": "http.response.body", "body": b""})
            return
        await self.app(scope, receive, send)


_NOT_FOUND_BODY = b'{"error":{"code":"HTTP_404","message":"Not Found","details":[]}}'


def _under(path: str, prefix: str) -> bool:
    return path == prefix or path.startswith(prefix + "/")


class BasePathMiddleware:
    """Lets the app answer under `/portfolio/ask-itu/...` as well as `/...`, whether or not the proxy strips the prefix.

    The prefix is removed once. `/portfolio/ask-itu/portfolio/ask-itu/api/chat/stream` is not an
    address of this app: it gets 404 here. Without this check the router, which also removes the
    ASGI `root_path`, would serve it, and the rate limiters would not recognise its path.
    """

    def __init__(self, app: ASGIApp, *, base_paths: Iterable[str]) -> None:
        self.app = app
        # Longest first, so that a base path that contains another one is matched whole.
        self.prefixes = sorted({path.rstrip("/") for path in base_paths if path.strip("/")}, key=len, reverse=True)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] not in ("http", "websocket") or not self.prefixes:
            await self.app(scope, receive, send)
            return
        path: str = scope.get("path", "")
        prefix = next((candidate for candidate in self.prefixes if _under(path, candidate)), None)
        if prefix is not None:
            path = path[len(prefix) :] or "/"
            scope = {**scope, "path": path}
            raw = scope.get("raw_path")
            if isinstance(raw, bytes) and raw.startswith(prefix.encode()):
                scope["raw_path"] = raw[len(prefix) :] or b"/"
        if any(_under(path, candidate) for candidate in self.prefixes):
            if scope["type"] == "http":
                await send(
                    {
                        "type": "http.response.start",
                        "status": 404,
                        "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(_NOT_FOUND_BODY)).encode())],
                    }
                )
                await send({"type": "http.response.body", "body": _NOT_FOUND_BODY})
            return
        await self.app(scope, receive, send)


class ApiCorsMiddleware:
    """Applies CORS to paths under `api_prefix` and leaves every other path without CORS headers."""

    def __init__(self, app: ASGIApp, *, allow_origin: str, api_prefix: str = "/api/") -> None:
        self.app = app
        self.api_prefix = api_prefix
        self.cors = CORSMiddleware(
            app,
            allow_origins=[allow_origin],
            allow_methods=["GET", "POST", "OPTIONS"],
            allow_headers=["Content-Type", "Accept"],
            max_age=600,
        )

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        is_api = scope["type"] == "http" and str(scope.get("path", "")).startswith(self.api_prefix)
        await (self.cors if is_api else self.app)(scope, receive, send)


class RootPathMiddleware:
    """Declares the proxy prefix as the ASGI `root_path`, which is what `FastAPI(root_path=...)` did
    before that parameter was deprecated. Starlette reads it when it matches routes and builds URLs."""

    def __init__(self, app: ASGIApp, *, root_path: str) -> None:
        self.app = app
        self.root_path = root_path.rstrip("/")

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if self.root_path and scope["type"] in ("http", "websocket"):
            scope = {**scope, "root_path": self.root_path}
        await self.app(scope, receive, send)
