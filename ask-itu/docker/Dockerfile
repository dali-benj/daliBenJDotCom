# syntax=docker/dockerfile:1.7@sha256:a57df69d0ea827fb7266491f2813635de6f17269be881f696fbfdf2d83dda33e
# One-ITU Intelligence Gateway: one Dockerfile, two runtime targets that share every Python layer.
#   docker compose build            (targets: mcp-server, web-app)
# Runtime images contain no PDF tooling (PyMuPDF is used only by the offline ingestion CLI),
# no build tools and no secrets. Both run as uid 10001 (REQ-QA-007).

ARG PYTHON_VERSION=3.12
ARG NODE_VERSION=24
ARG UV_VERSION=0.12.10
# Base images are pinned by digest (resolved 2026-12-29). To update: change the tag, then set the
# digest printed by `docker buildx imagetools inspect <image>:<tag> --format '{{.Manifest.Digest}}'`.
ARG PYTHON_DIGEST=sha256:df5f432ededef71dda688441d1e57f631b2427541ac6cce5cf65da41745d3f76
ARG NODE_DIGEST=sha256:deb5d6677935319519001805859a80efb24b45a7e9e291f574809f3b938eba6f
ARG UV_DIGEST=sha256:2bb3ebca0a796a155094a27773d290c4b074572e6107f171d88d086682fd2500

# ---- frontend bundle ---------------------------------------------------------------
FROM node:${NODE_VERSION}-alpine@${NODE_DIGEST} AS frontend
WORKDIR /build/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

# ---- Python dependencies -------------------------------------------------------------
FROM ghcr.io/astral-sh/uv:${UV_VERSION}@${UV_DIGEST} AS uv
FROM python:${PYTHON_VERSION}-slim@${PYTHON_DIGEST} AS deps
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never UV_PROJECT_ENVIRONMENT=/app/.venv
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project
COPY src ./src
RUN uv sync --frozen --no-dev --no-editable

# ---- shared runtime base ---------------------------------------------------------------
FROM python:${PYTHON_VERSION}-slim@${PYTHON_DIGEST} AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH=/app/.venv/bin:$PATH \
    ONE_ITU_HOME=/app \
    ONE_ITU_DATA_DIR=/app/data
RUN groupadd --gid 10001 app \
 && useradd --uid 10001 --gid 10001 --no-create-home --home-dir /app --shell /usr/sbin/nologin app \
 && mkdir -p /app/data/runtime \
 && chown -R 10001:10001 /app/data
WORKDIR /app
COPY --from=deps /app/.venv /app/.venv
USER 10001:10001

# ---- MCP server --------------------------------------------------------------------------
FROM runtime AS mcp-server
ENV MCP_HOST=0.0.0.0 MCP_PORT=8001
EXPOSE 8001
HEALTHCHECK --interval=30s --timeout=5s --retries=3 --start-period=15s \
  CMD ["python", "-c", "import sys, urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8001/health', timeout=4).status == 200 else 1)"]
CMD ["python", "-m", "mcp_server", "http"]

# ---- web app -------------------------------------------------------------------------------
FROM runtime AS web-app
COPY --from=frontend /build/frontend/dist /app/static
ENV WEB_HOST=0.0.0.0 WEB_PORT=8000 ONE_ITU_STATIC_DIR=/app/static
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --retries=3 --start-period=20s \
  CMD ["python", "-c", "import sys, urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).status == 200 else 1)"]
CMD ["python", "-m", "web_app"]
