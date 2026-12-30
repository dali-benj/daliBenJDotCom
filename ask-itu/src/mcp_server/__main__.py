"""Entry point: `python -m mcp_server [stdio|http]` or the `one-itu-mcp` script.

stdio is the default (local MCP clients, tests). `http` serves Streamable HTTP on MCP_HOST:MCP_PORT
at /mcp plus GET /health. The transport can also be chosen with the MCP_TRANSPORT variable.
The same server object runs on both (REQ-QA-009).
"""

from __future__ import annotations

import os
import sys


def main() -> None:
    transport = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("MCP_TRANSPORT", "stdio")
    if transport in ("-h", "--help"):
        print(__doc__)
        return
    if transport not in ("stdio", "http"):
        print(f"Unknown transport {transport!r}. Use 'stdio' or 'http'.", file=sys.stderr)
        raise SystemExit(2)

    from .app import build_http_app, mcp

    if transport == "stdio":
        mcp.run("stdio")
        return

    import uvicorn

    from one_itu_common.config import get_settings

    settings = get_settings()
    uvicorn.run(
        build_http_app(),
        host=settings.mcp_host,
        port=settings.mcp_port,
        # The port is published on 127.0.0.1 only, so the single peer is the local reverse proxy
        # or the web app: trusting its X-Forwarded-* headers is safe.
        proxy_headers=True,
        forwarded_allow_ips="*",
        log_level="warning",
        server_header=False,
        access_log=False,
    )


if __name__ == "__main__":
    main()
