"""Serving the built frontend bundle (REQ-CM-001, REQ-PF-004, REQ-SC-003).

Rules: `index.html` for the root, revalidated on every load (`no-cache`); content-hashed files under
`assets/` cached for a year; no directory listing; a request can never leave the bundle directory
(dot segments, hidden files and symlinks that point outside are refused).
"""

from __future__ import annotations

import mimetypes
import os
from pathlib import Path

from starlette.responses import FileResponse, HTMLResponse, PlainTextResponse, Response

_MIME_TYPES = {
    ".html": "text/html",
    ".js": "text/javascript",
    ".mjs": "text/javascript",
    ".css": "text/css",
    ".svg": "image/svg+xml",
    ".json": "application/json",
    ".map": "application/json",
    ".webmanifest": "application/manifest+json",
    ".woff2": "font/woff2",
    ".ico": "image/x-icon",
    ".txt": "text/plain",
}
_IMMUTABLE = "public, max-age=31536000, immutable"
_SHORT = "public, max-age=3600"
_REVALIDATE = "no-cache"

_NOT_BUILT_PAGE = """<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><title>One-ITU Intelligence Gateway</title></head>
<body>
<h1>One-ITU Intelligence Gateway</h1>
<p>The frontend has not been built. Run <code>npm ci &amp;&amp; npm run build</code> in <code>frontend/</code>,
or set <code>ONE_ITU_STATIC_DIR</code> to a built bundle.</p>
<p>The API is running: <a href="api/config">api/config</a>, <a href="api/tools">api/tools</a>,
<a href="health">health</a>.</p>
</body>
</html>
"""


def default_static_dir() -> Path | None:
    """ONE_ITU_STATIC_DIR, else `frontend/dist` of the checkout when it holds a built bundle."""
    configured = os.environ.get("ONE_ITU_STATIC_DIR")
    if configured:
        return Path(configured)
    roots = [Path(os.environ["ONE_ITU_HOME"])] if os.environ.get("ONE_ITU_HOME") else []
    roots += list(Path(__file__).resolve().parents)
    for root in roots:
        candidate = root / "frontend" / "dist"
        if (candidate / "index.html").is_file():
            return candidate
    return None


class StaticBundle:
    def __init__(self, directory: Path | None) -> None:
        self._root = directory.resolve() if directory is not None and (directory / "index.html").is_file() else None

    @property
    def available(self) -> bool:
        return self._root is not None

    def _resolve(self, relative: str) -> Path | None:
        if self._root is None:
            return None
        parts = relative.split("/")
        if any(part in ("", ".", "..") or part.startswith(".") or "\\" in part or "\x00" in part for part in parts):
            return None
        candidate = (self._root / relative).resolve()
        if not candidate.is_relative_to(self._root) or not candidate.is_file():
            return None
        return candidate

    def respond(self, path: str, if_none_match: str | None = None) -> Response:
        """The response for a request path below the app root (`""` is the page itself)."""
        relative = path.strip("/")
        if not relative:
            if self._root is None:
                return HTMLResponse(_NOT_BUILT_PAGE, headers={"Cache-Control": _REVALIDATE})
            relative = "index.html"
        file = self._resolve(relative)
        if file is None:
            return PlainTextResponse("Not found", status_code=404)
        if relative == "index.html":
            cache = _REVALIDATE
        elif relative.startswith("assets/"):
            cache = _IMMUTABLE
        else:
            cache = _SHORT
        media_type = _MIME_TYPES.get(file.suffix.lower()) or mimetypes.guess_type(file.name)[0] or "application/octet-stream"
        response = FileResponse(file, media_type=media_type, headers={"Cache-Control": cache}, stat_result=file.stat())
        if if_none_match and if_none_match == response.headers.get("etag"):
            return Response(status_code=304, headers={"ETag": response.headers["etag"], "Cache-Control": cache})
        return response
