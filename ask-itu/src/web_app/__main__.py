"""Entry point: `python -m web_app` or the `one-itu-web` script. Serves on WEB_HOST:WEB_PORT (default 127.0.0.1:8000).

One process, one event loop: the daily budget, the LIVE-turn slots and the rate limiter are
in-process state, and the SRS concurrency target (REQ-PF-005) does not need more.
"""

from __future__ import annotations

import logging
import os

import uvicorn

from .main import MAX_STREAMS, create_app

# Connections the server accepts at once; beyond it uvicorn answers 503 by itself. Well above
# MAX_STREAMS, so that the app's own 503 (with Retry-After) is what a visitor normally gets, and
# the other requests (page, config, graph, health) still have room while every stream slot is taken.
LIMIT_CONCURRENCY = 4 * MAX_STREAMS


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "httpx2"):  # their INFO lines log one line per provider and MCP request
        logging.getLogger(noisy).setLevel(logging.WARNING)
    host = os.environ.get("WEB_HOST") or "127.0.0.1"
    port = int(os.environ.get("WEB_PORT") or "8000")
    uvicorn.run(
        create_app(),
        host=host,
        port=port,
        # The port is published on 127.0.0.1 only: the single peer is the local reverse proxy.
        proxy_headers=True,
        forwarded_allow_ips="*",
        log_level="warning",
        access_log=False,  # no client addresses and no request lines in the logs (SAD VC-06.1)
        timeout_graceful_shutdown=5,
        limit_concurrency=LIMIT_CONCURRENCY,
        server_header=False,
    )


if __name__ == "__main__":
    main()
