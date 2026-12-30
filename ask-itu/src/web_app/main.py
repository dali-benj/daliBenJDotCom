"""FastAPI application of the web playground (SAD VC-02.1 orchestration layer, VC-02.2 `web_app/main.py`).

Implements REQ-FN-401..404 (MCP client orchestration, SSE telemetry, citation enforcement, cached
replay), REQ-SW-004 (LLM adapter), REQ-UI-004 and REQ-UI-006 (preloaded prompts, degradation
notices), REQ-CM-001 and REQ-CM-005 (base path, CORS), REQ-QA-004..006 (rate limit and daily
ceiling, secrets, injection separation), REQ-SC-003 (security headers) and REQ-PF-004 (stream start).

HTTP surface, relative to the base path (`/portfolio/ask-itu` in production):

    GET  api/config         app, LLM availability, preloaded prompts, corpus facts, limits
    GET  api/tools          the MCP tool catalog, discovered over MCP
    GET  api/graph          a conflict subgraph, fetched over MCP
    POST api/chat/stream    one chat turn as Server-Sent Events
    GET  health             liveness of this app, the MCP server and the LLM gate
    GET  everything else    the built frontend bundle

The app answers with or without the reverse proxy stripping the prefix: the ASGI `root_path` comes
from ROOT_PATH and BasePathMiddleware removes the prefix once, before the rate limiters and CORS.

Load limits: a per-address limit on the chat stream, on api/graph and (a generous one) on the other
read endpoints; MAX_STREAMS chat streams at a time in any mode (503 with Retry-After beyond that);
the MCP probe behind `health` is cached for HEALTH_CACHE_S.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import anyio
import httpx
from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.responses import JSONResponse, Response

from one_itu_common.config import PUBLIC_BASE_PATH, Settings, get_settings
from one_itu_common.db import RuntimeDB, fallback_runtime_db_path
from one_itu_common.http_middleware import RateLimitMiddleware, SecurityHeadersMiddleware

from . import __version__
from .budget import LlmGate, UsageLedger
from .corpus_info import CorpusInfo, HealthFetcher, http_health_fetcher
from .hero_prompts import HERO_DOC_IDS, HERO_PROMPTS
from .http_layers import ApiCorsMiddleware, BasePathMiddleware, BasePathRedirectMiddleware, RootPathMiddleware
from .llm_adapter import ChatModel, build_chat_model
from .mcp_gateway import McpGateway, McpUnavailable, ToolGateway
from .replays import SEED_DIR, ReplayPace, ReplayStore
from .sse import PING_INTERVAL_S, SseResponse
from .static_files import StaticBundle, default_static_dir
from .tool_catalog import GRAPH_TOOL, suite_of
from .turns import ANSWER_CHUNK_DELAY_S, MAX_LIVE_TURNS, SLOT_WAIT_S, ChatTurn, TurnService

logger = logging.getLogger("one_itu.web")

APP_NAME = "One-ITU Intelligence Gateway"
DISCLAIMER = (
    "Independent, unofficial proof of concept. Not affiliated with or endorsed by the ITU. Outputs are "
    "informational and are not legal or regulatory advice; only the official ITU publications are authoritative."
)
MAX_PROMPT_CHARS = 2000
MAX_BODY_BYTES = 16 * 1024
MAX_GRAPH_DOCS = 10
# Chat streams served at the same time, whatever their mode. A replay costs no tokens but each open
# stream holds memory, and the container has a fixed limit. REQ-PF-005 needs 10.
MAX_STREAMS = 50
STREAM_RETRY_AFTER_S = 5
# The read endpoints (config, tools, health) are cheap, so their limit only stops a flood from one address.
READ_REQUESTS_PER_MINUTE = 120
DAY_S = 86_400.0
READ_PATHS = ("/api/config", "/api/tools", "/health")
# `health` asks the MCP server for its tool list and its own health. The answer is reused for this long.
HEALTH_CACHE_S = 5.0
_GRAPH_SESSION = "web-app:graph"
_UNSET: Any = object()


class ChatRequest(BaseModel):
    """Body of POST api/chat/stream. Unknown fields are ignored so the frontend can evolve."""

    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    prompt: str = Field(min_length=1, max_length=MAX_PROMPT_CHARS)
    prompt_id: str | None = Field(default=None, max_length=64, pattern=r"^[A-Za-z0-9_.-]+$")
    session_id: str = Field(min_length=8, max_length=128, pattern=r"^[A-Za-z0-9_.:-]+$")
    force_replay: bool = False


@dataclass
class Services:
    """Everything the routes share. Tests reach it as `app.state.services`."""

    settings: Settings
    gateway: ToolGateway
    model: ChatModel | None
    ledger: UsageLedger
    gate: LlmGate
    replays: ReplayStore
    turns: TurnService
    corpus: CorpusInfo
    static: StaticBundle
    streams: StreamSlots
    mcp_probe: McpProbe = None  # type: ignore[assignment]  # set by create_app, it needs `corpus`


class StreamSlots:
    """Counts the chat streams that are open. One event loop, so a plain counter is enough."""

    def __init__(self, limit: int) -> None:
        self.limit = limit
        self.open = 0

    def take(self) -> bool:
        if self.open >= self.limit:
            return False
        self.open += 1
        return True

    def give_back(self) -> None:
        self.open = max(0, self.open - 1)


class McpProbe:
    """The MCP part of `health` (tool list and corpus health), asked at most once per `ttl_s`.

    Concurrent requests wait for the one probe that is running instead of each starting their own.
    A failed probe is cached as well: during an outage every `health` request would otherwise retry.
    """

    def __init__(self, gateway: ToolGateway, corpus: CorpusInfo, ttl_s: float) -> None:
        self._gateway = gateway
        self._corpus = corpus
        self._ttl_s = ttl_s
        self._lock = anyio.Lock()
        self._expires = 0.0
        self._value: dict[str, Any] | None = None

    async def get(self) -> dict[str, Any]:
        async with self._lock:
            if self._value is None or anyio.current_time() >= self._expires:
                self._value = await self._probe()
                self._expires = anyio.current_time() + self._ttl_s
            return self._value

    async def _probe(self) -> dict[str, Any]:
        reachable, tool_count = True, 0
        try:
            tool_count = len((await self._gateway.list_tools(refresh=True)).tools)
        except McpUnavailable:
            reachable = False
        corpus = await self._corpus.mcp_corpus_health() if reachable else None
        return {"reachable": reachable, "tools": tool_count, "corpus": corpus}


def warn_if_usd_cap_is_not_enforced(settings: Settings, model_configured: bool) -> bool:
    """LLM_DAILY_USD_CAP needs prices. Without them only the token budget limits the bill: say so once at startup."""
    priced = settings.llm_usd_per_mtok_input > 0 or settings.llm_usd_per_mtok_output > 0
    if not model_configured or priced or settings.llm_daily_usd_cap <= 0:
        return False
    logger.warning(
        "LLM_DAILY_USD_CAP is set, but LLM_USD_PER_MTOK_INPUT and LLM_USD_PER_MTOK_OUTPUT are 0, so the USD cap "
        "is not enforced. The daily ceiling is LLM_DAILY_TOKEN_BUDGET=%d tokens.",
        settings.llm_daily_token_budget,
    )
    return True


def api_error(status: int, code: str, message: str, *, details: list[dict[str, Any]] | None = None) -> JSONResponse:
    """The one error shape of the API: {"error": {"code", "message", "details"}}. No traces, no upstream bodies."""
    return JSONResponse({"error": {"code": code, "message": message, "details": details or []}}, status_code=status)


def _mcp_down() -> JSONResponse:
    return api_error(503, "MCP_UNAVAILABLE", "The MCP server is not reachable right now. Try again shortly.")


def open_runtime_db(settings: Settings) -> RuntimeDB | None:
    """runtime.db at the configured path, else in the temp folder, else None (budget and replays then live in memory)."""
    for configured in (True, False):
        try:
            path = settings.runtime_db if configured else fallback_runtime_db_path()  # private per-user temp folder
            return RuntimeDB(path)
        except (OSError, sqlite3.Error):
            logger.warning("runtime.db cannot be opened at its %s location", "configured" if configured else "fallback")
    return None


async def _read_body(request: Request, limit: int) -> bytes | None:
    """The request body, or None when it is larger than `limit` (declared or actual)."""
    declared = request.headers.get("content-length")
    if declared and declared.isdigit() and int(declared) > limit:
        return None
    body = bytearray()
    async for chunk in request.stream():
        body.extend(chunk)
        if len(body) > limit:
            return None
    return bytes(body)


def _validation_details(error: ValidationError) -> list[dict[str, Any]]:
    return [
        {"field": ".".join(str(part) for part in item["loc"]), "rule": item["type"], "message": item["msg"]}
        for item in error.errors(include_url=False, include_input=False, include_context=False)
    ]


async def _parse_chat_request(request: Request) -> ChatRequest | JSONResponse:
    # Requiring JSON forces a CORS preflight on cross-origin pages, so another site cannot spend the LLM budget.
    if request.headers.get("content-type", "").split(";")[0].strip().lower() != "application/json":
        return api_error(415, "UNSUPPORTED_MEDIA_TYPE", "Send the request as application/json.")
    raw = await _read_body(request, MAX_BODY_BYTES)
    if raw is None:
        return api_error(413, "PAYLOAD_TOO_LARGE", f"The request body is larger than {MAX_BODY_BYTES} bytes.")
    try:
        return ChatRequest.model_validate(json.loads(raw))
    except ValueError as exc:  # JSONDecodeError and pydantic's ValidationError are both ValueErrors
        if not isinstance(exc, ValidationError):
            return api_error(422, "VALIDATION_ERROR", "The request body is not valid JSON.")
        details = _validation_details(exc)
        too_long = any(item["field"] == "prompt" and item["rule"] == "string_too_long" for item in details)
        message = (
            f"The prompt is longer than {MAX_PROMPT_CHARS} characters."
            if too_long
            else f"{len(details)} invalid field(s) in the request."
        )
        return api_error(422, "VALIDATION_ERROR", message, details=details)


def _parse_doc_ids(raw: str | None) -> list[str] | JSONResponse:
    if raw is None or not raw.strip():
        return list(HERO_DOC_IDS)
    doc_ids = [part.strip() for part in raw.split(",") if part.strip()]
    if not doc_ids or len(doc_ids) > MAX_GRAPH_DOCS or any(len(doc_id) > 80 for doc_id in doc_ids):
        return api_error(
            422, "VALIDATION_ERROR", f"doc_ids takes 1 to {MAX_GRAPH_DOCS} comma-separated document identifiers of at most 80 characters."
        )
    return doc_ids


def create_app(
    settings: Settings | None = None,
    *,
    gateway: ToolGateway | None = None,
    model: ChatModel | None = _UNSET,
    runtime_db: RuntimeDB | None = _UNSET,
    static_dir: Path | None = _UNSET,
    mcp_health: HealthFetcher | None = None,
    seed_dir: Path = SEED_DIR,
    replay_pace: ReplayPace | None = None,
    max_live_turns: int = MAX_LIVE_TURNS,
    slot_wait_s: float = SLOT_WAIT_S,
    ping_interval_s: float = PING_INTERVAL_S,
    answer_chunk_delay_s: float = ANSWER_CHUNK_DELAY_S,
    max_streams: int = MAX_STREAMS,
    health_cache_s: float = HEALTH_CACHE_S,
) -> FastAPI:
    """Build the app. Every dependency can be replaced, which is how the tests run it without network."""
    settings = settings or get_settings()
    own_gateway = McpGateway(settings.mcp_url) if gateway is None else None
    tool_gateway: ToolGateway = gateway if gateway is not None else own_gateway  # type: ignore[assignment]
    own_model = build_chat_model(settings) if model is _UNSET else None
    chat_model: ChatModel | None = own_model if model is _UNSET else model
    own_db = open_runtime_db(settings) if runtime_db is _UNSET else None
    database: RuntimeDB | None = own_db if runtime_db is _UNSET else runtime_db
    http = httpx.AsyncClient(headers={"User-Agent": f"one-itu-web-app/{__version__}"}) if mcp_health is None else None

    warn_if_usd_cap_is_not_enforced(settings, chat_model is not None)
    ledger = UsageLedger(database, settings)
    gate = LlmGate(configured=chat_model is not None, ledger=ledger)
    replays = ReplayStore(database, seed_dir)
    replays.load_seeds()
    services = Services(
        settings=settings,
        gateway=tool_gateway,
        model=chat_model,
        ledger=ledger,
        gate=gate,
        replays=replays,
        turns=TurnService(
            settings=settings, gateway=tool_gateway, model=chat_model, ledger=ledger, gate=gate, replays=replays,
            pace=replay_pace, max_live_turns=max_live_turns, slot_wait_s=slot_wait_s,
            answer_chunk_delay_s=answer_chunk_delay_s,
        ),
        corpus=CorpusInfo(tool_gateway, mcp_health or http_health_fetcher(settings.mcp_url, http)),  # type: ignore[arg-type]
        static=StaticBundle(default_static_dir() if static_dir is _UNSET else static_dir),
        streams=StreamSlots(max_streams),
    )
    services.mcp_probe = McpProbe(tool_gateway, services.corpus, health_cache_s)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        async with anyio.create_task_group() as group:
            if own_gateway is not None:
                await group.start(own_gateway.run)  # returns once connected, or after the first failed attempt
            logger.info(
                "web app ready: llm=%s replays=%d static=%s",
                "configured" if chat_model is not None else "not configured",
                len(replays.available_ids()),
                "bundle" if services.static.available else "not built",
            )
            try:
                yield
            finally:
                if own_gateway is not None:
                    own_gateway.close()
                group.cancel_scope.cancel()
        if http is not None:
            await http.aclose()
        if own_model is not None:
            await own_model.aclose()
        if own_db is not None:
            own_db.close()

    app = FastAPI(
        title=APP_NAME,
        version=__version__,
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    # A slash redirect built by the framework is an absolute URL without the proxy prefix. None is ever sent.
    app.router.redirect_slashes = False
    app.state.services = services
    _add_routes(app, services, ping_interval_s)
    _add_middleware(app, settings)
    return app


def _add_middleware(app: FastAPI, settings: Settings) -> None:
    """Pure-ASGI layers. The last one added is the outermost.

    BasePathMiddleware sits outside CORS and the limiters: they match the path that the router will
    match, so a repeated prefix cannot be used to reach a route past its limit.
    """
    base_paths = {PUBLIC_BASE_PATH, settings.root_path}
    app.add_middleware(RootPathMiddleware, root_path=settings.root_path)
    app.add_middleware(RateLimitMiddleware, limit=READ_REQUESTS_PER_MINUTE, paths=READ_PATHS, methods=("GET", "HEAD"))
    app.add_middleware(RateLimitMiddleware, limit=settings.mcp_requests_per_minute, paths=("/api/graph",), methods=("GET",))
    # Questions per address over the last 24 hours. The answer does not state the number: the page
    # only says that the day's questions are used up. Added before the per-minute limiter, so it
    # sits inside it: a request that the per-minute limiter refuses does not use up the day.
    if settings.chat_turns_per_day > 0:
        app.add_middleware(
            RateLimitMiddleware,
            limit=settings.chat_turns_per_day,
            window_s=DAY_S,
            paths=("/api/chat/stream",),
            methods=("POST",),
            code="DAILY_LIMIT_REACHED",
            message="You have used all of today's questions.",
        )
    # Replays cost nothing but pass the same limits: the path is limited, whatever mode the turn ends up in.
    app.add_middleware(
        RateLimitMiddleware,
        limit=settings.chat_turns_per_minute,
        paths=("/api/chat/stream",),
        methods=("POST",),
        message="Too many questions in a short time.",
    )
    # Outside the limiters, so that a 429 also carries the CORS headers and the allowed origin can read it.
    app.add_middleware(ApiCorsMiddleware, allow_origin=settings.cors_allow_origin)
    app.add_middleware(BasePathMiddleware, base_paths=base_paths)
    app.add_middleware(BasePathRedirectMiddleware, base_paths=base_paths)
    app.add_middleware(SecurityHeadersMiddleware)


def _add_routes(app: FastAPI, services: Services, ping_interval_s: float) -> None:
    settings = services.settings

    @app.exception_handler(StarletteHTTPException)
    async def http_error(_: Request, exc: StarletteHTTPException) -> JSONResponse:
        return api_error(exc.status_code, f"HTTP_{exc.status_code}", str(exc.detail))

    @app.get("/api/config")
    async def config() -> dict[str, Any]:
        reason = services.gate.unavailable_reason()
        available = services.replays.available_ids()
        return {
            "app": {
                "name": APP_NAME,
                "version": __version__,
                "public_base_url": settings.public_base_url,
                "public_mcp_url": settings.public_mcp_url,
            },
            "llm": {
                "available": reason is None,
                "model": services.model.model if services.model is not None else None,
                "reason": reason,
            },
            "hero_prompts": [hero.public(hero.id in available) for hero in HERO_PROMPTS],
            "corpus": await services.corpus.summary(),
            "limits": {
                "chat_turns_per_minute": settings.chat_turns_per_minute,
                "mcp_requests_per_minute": settings.mcp_requests_per_minute,
                "max_prompt_chars": MAX_PROMPT_CHARS,
                "max_payload_bytes": settings.max_payload_bytes,
            },
            "disclaimer": DISCLAIMER,
        }

    @app.get("/api/tools")
    async def tools() -> Response:
        try:
            catalog = await services.gateway.list_tools()
        except McpUnavailable:
            return _mcp_down()
        return JSONResponse(
            {
                "server": {"name": catalog.server_name, "version": catalog.server_version},
                "protocol_version": catalog.protocol_version,
                "tools": [
                    {
                        "name": tool.name,
                        "title": tool.title,
                        "description": tool.description,
                        "suite": suite_of(tool.name),
                        "input_schema": tool.input_schema,
                        "annotations": tool.annotations,
                    }
                    for tool in catalog.tools
                    if suite_of(tool.name) is not None
                ],
            }
        )

    @app.get("/api/graph")
    async def graph(doc_ids: str | None = None, depth: str = "1") -> Response:
        seeds = _parse_doc_ids(doc_ids)
        if isinstance(seeds, JSONResponse):
            return seeds
        if depth not in ("1", "2"):
            return api_error(422, "VALIDATION_ERROR", "depth is 1 or 2.")
        try:
            outcome = await services.gateway.call_tool(
                GRAPH_TOOL, {"doc_ids": seeds, "depth": int(depth)}, session_id=_GRAPH_SESSION
            )
        except McpUnavailable:
            return _mcp_down()
        error = outcome.envelope.get("error")
        if error is not None or outcome.envelope.get("data") is None:
            code = (error or {}).get("code", "BAD_TOOL_OUTPUT")
            message = (error or {}).get("message", "The graph tool returned no data.")
            return api_error(422 if code == "VALIDATION_ERROR" else 502, code, message, details=(error or {}).get("details"))
        return JSONResponse({"graph": outcome.envelope["data"], "envelope": outcome.envelope})

    @app.post("/api/chat/stream")
    async def chat_stream(request: Request) -> Response:
        parsed = await _parse_chat_request(request)
        if isinstance(parsed, JSONResponse):
            return parsed
        if not services.streams.take():
            busy = api_error(
                503, "SERVER_BUSY", "The playground is serving its maximum number of chat streams. Try again in a few seconds."
            )
            busy.headers["Retry-After"] = str(STREAM_RETRY_AFTER_S)
            return busy
        turn = ChatTurn(parsed.prompt, parsed.prompt_id, parsed.session_id, parsed.force_replay)
        return SseResponse(
            lambda sink: services.turns.run(turn, sink), ping_interval_s=ping_interval_s, on_close=services.streams.give_back
        )

    @app.get("/health")
    async def health() -> JSONResponse:
        mcp = await services.mcp_probe.get()
        reason = services.gate.unavailable_reason()
        ok = mcp["reachable"] and bool(mcp["corpus"] and mcp["corpus"].get("ok"))
        body = {
            "status": "ok" if ok else "degraded",
            "service": "web-app",
            "version": __version__,
            "mcp": mcp,
            "llm": {"configured": services.model is not None, "available": reason is None, "reason": reason},
            "replays": len(services.replays.available_ids()),
        }
        return JSONResponse(body, status_code=200 if ok else 503)

    @app.api_route("/{path:path}", methods=["GET", "HEAD"], include_in_schema=False)
    async def static(path: str, request: Request) -> Response:
        if path == "api" or path.startswith("api/"):
            return api_error(404, "HTTP_404", "Not Found")
        return services.static.respond(path, request.headers.get("if-none-match"))


def app_factory() -> FastAPI:
    """Entry point for `uvicorn web_app.main:app_factory --factory`."""
    return create_app()
