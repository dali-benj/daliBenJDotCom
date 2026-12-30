"""The HTTP surface of the web app (REQ-CM-001, REQ-CM-005, REQ-QA-004, REQ-QA-005, REQ-SC-003, REQ-PF-004).

Covers the JSON endpoints, request validation, the rate limit, MCP outages, static files, security
headers, CORS, the base path with and without a stripping proxy, and the SSE transport itself.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

import anyio
import httpx
import pytest

from one_itu_common.http_middleware import DEFAULT_CSP
from test_web_support import (
    SECRET_KEY,
    SESSION,
    FakeGateway,
    ScriptedModel,
    all_of,
    answer,
    answer_text,
    build_app,
    client_for,
    first,
    make_envelope,
    make_settings,
    parse_sse,
    raw_request,
    run_turn,
    tool_round,
    types_of,
)
from web_app import __version__
from web_app.hero_prompts import HERO_DOC_IDS, HERO_PROMPTS
from web_app.http_layers import RootPathMiddleware
from web_app.llm_adapter import ChatResult, OpenAICompatibleChat, Usage
from web_app.mcp_gateway import McpUnavailable
from web_app.tool_catalog import TOOL_SUITES
from web_app.turns import MAX_LIVE_TURNS

pytestmark = pytest.mark.anyio

BASE = "/portfolio/ask-itu"
CUSTOM = "What is the allocation at 26 GHz?"
RESOLVE = ("resolve_rr_footnote", {"footnote_ids": ["5.430A", "5.431"]})
GOOD_ANSWER = "The band is identified for IMT in Region 1 [[RR 5.430A]]."
BOUNDARY = make_envelope(
    {"corpus_boundary": {"ingested_recommendations": [f"ITU-T Y.{n}" for n in range(20)], "status_checked_utc": "2026-12-29"}},
    source="ITU_STANDARDS_GRAPH", verification="NOT_FOUND",
)
SECURITY_HEADERS = {
    "strict-transport-security": "max-age=31536000",
    "x-content-type-options": "nosniff",
    "referrer-policy": "strict-origin-when-cross-origin",
    "x-frame-options": "DENY",
    "content-security-policy": DEFAULT_CSP,
}


def chat_body(prompt: str = CUSTOM, **overrides) -> dict:
    return {"prompt": prompt, "prompt_id": None, "session_id": SESSION, "force_replay": False, **overrides}


def json_post(body: dict | bytes) -> dict:
    return {"headers": {"content-type": "application/json"}, "body": body if isinstance(body, bytes) else json.dumps(body).encode()}


class SlowModel:
    """A model that takes `delay_s` to answer, to observe the stream while a turn is in flight."""

    model = "slow-model"

    def __init__(self, delay_s: float) -> None:
        self.delay_s = delay_s
        self.cancelled = False

    async def complete(self, messages, *, tools=(), allow_tool_calls=True, max_tokens) -> ChatResult:
        try:
            await anyio.sleep(self.delay_s)
        except anyio.get_cancelled_exc_class():
            self.cancelled = True
            raise
        return ChatResult(content="Nothing to report.", tool_calls=(), usage=Usage(10, 5), finish_reason="stop")


@pytest.fixture
def bundle(tmp_path: Path) -> Path:
    root = tmp_path / "bundle"
    (root / "assets").mkdir(parents=True)
    (root / "index.html").write_text('<!doctype html><title>One-ITU</title><script type="module" src="assets/app-3f9a1c.js"></script>')
    (root / "assets" / "app-3f9a1c.js").write_text("console.log('one-itu');")
    (root / "assets" / "app-3f9a1c.css").write_text("body{margin:0}")
    (root / "favicon.svg").write_text("<svg xmlns='http://www.w3.org/2000/svg'/>")
    (root / ".env").write_text("LLM_API_KEY=should-never-be-served")
    (tmp_path / "outside.txt").write_text("outside the bundle")
    os.symlink(tmp_path / "outside.txt", root / "link.txt")
    return root


# ---- api/config, api/tools, api/graph, health -------------------------------------------------


async def test_config_reports_app_llm_prompts_corpus_and_limits(tmp_path):
    gateway = FakeGateway()
    gateway.overrides["trace_normative_refs"] = BOUNDARY
    settings = make_settings(tmp_path)
    app, _, _ = build_app(tmp_path, gateway=gateway, model=ScriptedModel([]), settings=settings)
    async with client_for(app) as client:
        response = await client.get("/api/config")
    body = response.json()

    assert response.status_code == 200 and set(body) == {"app", "llm", "hero_prompts", "corpus", "limits", "disclaimer"}
    assert body["app"] == {
        "name": "One-ITU Intelligence Gateway", "version": __version__,
        "public_base_url": settings.public_base_url, "public_mcp_url": settings.public_mcp_url,
    }
    assert body["llm"] == {"available": True, "model": "fake-model-1", "reason": None}
    assert [hero["id"] for hero in body["hero_prompts"]] == [hero.id for hero in HERO_PROMPTS]
    hero = body["hero_prompts"][0]
    assert set(hero) == {"id", "title", "subtitle", "prompt", "suites", "is_hero", "replay_available"}
    assert hero["is_hero"] is True and hero["suites"] == ["A", "B", "C"] and hero["replay_available"] is True
    assert body["corpus"] == {
        "rr_edition": "2024", "rr_slice": {"start_mhz": 3300.0, "end_mhz": 3800.0}, "rr_footnotes": 27,
        "recommendations": 20, "status_checked_utc": "2026-12-29", "built_utc": "2026-12-29T21:10:30Z",
    }
    assert body["limits"] == {
        "chat_turns_per_minute": settings.chat_turns_per_minute, "mcp_requests_per_minute": settings.mcp_requests_per_minute,
        "max_prompt_chars": 2000, "max_payload_bytes": settings.max_payload_bytes,
    }
    assert "not affiliated" in body["disclaimer"].casefold()
    assert all(session.startswith("web-app:") for _, _, session in gateway.calls)


async def test_config_without_a_model_and_without_mcp_still_answers(tmp_path):
    app, _, _ = build_app(tmp_path, gateway=FakeGateway(down=True), model=None, seed_dir=tmp_path)
    async with client_for(app) as client:
        body = (await client.get("/api/config")).json()
    assert body["llm"] == {"available": False, "model": None, "reason": "NO_API_KEY"}
    assert body["corpus"] is None
    assert [hero["replay_available"] for hero in body["hero_prompts"]] == [False] * len(HERO_PROMPTS)


async def test_tools_lists_the_catalog_discovered_over_mcp(tmp_path):
    app, gateway, _ = build_app(tmp_path)
    async with client_for(app) as client:
        body = (await client.get("/api/tools")).json()
    assert body["server"] == {"name": "one-itu-gateway", "version": "1.0.0"} and body["protocol_version"] == "2026-07-28"
    assert {tool["name"]: tool["suite"] for tool in body["tools"]} == TOOL_SUITES
    tool = body["tools"][0]
    assert set(tool) == {"name", "title", "description", "suite", "input_schema", "annotations"}
    assert tool["annotations"]["readOnlyHint"] is True and tool["input_schema"]["type"] == "object"
    assert gateway.list_calls == 1


async def test_graph_defaults_to_the_hero_documents_and_passes_parameters(tmp_path):
    app, gateway, _ = build_app(tmp_path)
    async with client_for(app) as client:
        default = await client.get("/api/graph")
        chosen = await client.get("/api/graph", params={"doc_ids": "ITU-R M.2150, ITU-T Y.3102", "depth": "2"})
    body = default.json()
    assert default.status_code == 200 and set(body) == {"graph", "envelope"}
    assert body["graph"] == body["envelope"]["data"] and body["graph"]["nodes"] and body["graph"]["edges"]
    assert body["envelope"]["provenance"]["source_system"] == "ITU_STANDARDS_GRAPH"
    assert chosen.status_code == 200
    assert [(name, arguments) for name, arguments, _ in gateway.calls] == [
        ("get_conflict_subgraph", {"doc_ids": list(HERO_DOC_IDS), "depth": 1}),
        ("get_conflict_subgraph", {"doc_ids": ["ITU-R M.2150", "ITU-T Y.3102"], "depth": 2}),
    ]


@pytest.mark.parametrize("query", ["depth=3", "depth=x", "doc_ids=" + ",".join(f"D{n}" for n in range(11)), "doc_ids=" + "x" * 81])
async def test_graph_rejects_bad_parameters(tmp_path, query):
    app, gateway, _ = build_app(tmp_path)
    async with client_for(app) as client:
        response = await client.get(f"/api/graph?{query}")
    assert response.status_code == 422 and response.json()["error"]["code"] == "VALIDATION_ERROR"
    assert gateway.calls == []


async def test_graph_reports_a_tool_error_without_its_internals(tmp_path):
    gateway = FakeGateway()
    gateway.overrides["get_conflict_subgraph"] = make_envelope(
        None, source="ITU_STANDARDS_GRAPH", verification="NOT_FOUND",
        error={"code": "CORPUS_UNAVAILABLE", "message": "The corpus database cannot be read.", "retryable": True},
    )
    app, _, _ = build_app(tmp_path, gateway=gateway)
    async with client_for(app) as client:
        response = await client.get("/api/graph")
    assert response.status_code == 502
    assert response.json()["error"]["code"] == "CORPUS_UNAVAILABLE" and "Traceback" not in response.text


async def test_health_is_200_when_mcp_and_corpus_are_fine(tmp_path):
    app, _, _ = build_app(tmp_path, model=None)
    async with client_for(app) as client:
        response = await client.get("/health")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ok", "service": "web-app", "version": __version__,
        "mcp": {"reachable": True, "tools": 13, "corpus": {"ok": True, "rr_footnotes": 27, "built_utc": "2026-12-29T21:10:30Z"}},
        "llm": {"configured": False, "available": False, "reason": "NO_API_KEY"},
        "replays": len(HERO_PROMPTS),
    }


async def test_health_is_503_when_the_corpus_is_not_ok(tmp_path):
    async def broken_corpus() -> dict:
        return {"status": "degraded", "corpus": {"ok": False, "error": "corpus.db is missing"}}

    app, _, _ = build_app(tmp_path, model=ScriptedModel([]), mcp_health=broken_corpus)
    async with client_for(app) as client:
        response = await client.get("/health")
    body = response.json()
    assert response.status_code == 503 and body["status"] == "degraded"
    assert body["mcp"]["reachable"] is True and body["mcp"]["corpus"]["ok"] is False
    assert body["llm"] == {"configured": True, "available": True, "reason": None}


# ---- MCP outage ---------------------------------------------------------------------------------


@pytest.mark.parametrize("path", ["/api/tools", "/api/graph"])
async def test_mcp_down_is_a_clean_503(tmp_path, path):
    app, _, _ = build_app(tmp_path, gateway=FakeGateway(down=True))
    async with client_for(app) as client:
        response = await client.get(path)
    assert response.status_code == 503 and response.headers["content-type"] == "application/json"
    assert response.json() == {
        "error": {"code": "MCP_UNAVAILABLE", "message": "The MCP server is not reachable right now. Try again shortly.", "details": []}
    }


async def test_mcp_down_health_is_503_and_says_so(tmp_path):
    async def no_health() -> None:
        return None

    app, _, _ = build_app(tmp_path, gateway=FakeGateway(down=True), mcp_health=no_health)
    async with client_for(app) as client:
        response = await client.get("/health")
    assert response.status_code == 503
    assert response.json()["mcp"] == {"reachable": False, "tools": 0, "corpus": None}


async def test_mcp_down_live_turn_ends_with_status_and_error_events(tmp_path):
    model = ScriptedModel([])
    app, _, _ = build_app(tmp_path, gateway=FakeGateway(down=True), model=model)
    response, events = await run_turn(app, CUSTOM)

    assert response.status_code == 200 and types_of(events) == ["meta", "status", "error", "done"]
    status = first(events, "status")
    assert (status["level"], status["source"], status["code"]) == ("error", "MCP", "MCP_UNAVAILABLE")
    assert first(events, "error")["code"] == "MCP_UNAVAILABLE" and "Traceback" not in response.text
    assert model.requests == [] and app.state.services.turns.live_slots_free == MAX_LIVE_TURNS


async def test_mcp_lost_in_the_middle_of_a_turn_is_reported_and_the_turn_completes(tmp_path):
    class FailingCalls(FakeGateway):
        async def call_tool(self, name, arguments, *, session_id):
            raise McpUnavailable("connection lost")

    model = ScriptedModel([tool_round(RESOLVE), answer("The gateway holds no verified data for this question.")])
    app, _, _ = build_app(tmp_path, gateway=FailingCalls(), model=model)
    _, events = await run_turn(app, CUSTOM)

    result = first(events, "tool_result")
    assert result["is_error"] is True and result["envelope"]["error"]["code"] == "MCP_UNAVAILABLE"
    assert [status["code"] for status in all_of(events, "status") if status["level"] == "error"] == ["MCP_UNAVAILABLE"]
    assert "no verified data" in answer_text(events) and types_of(events)[-1] == "done"


async def test_an_unexpected_failure_becomes_an_error_event_without_details(tmp_path, caplog):
    def explode(_messages):
        raise RuntimeError("internal detail that must stay on the server")

    app, _, _ = build_app(tmp_path, model=ScriptedModel([explode]))
    with caplog.at_level(logging.ERROR):
        response, events = await run_turn(app, CUSTOM)
    assert types_of(events)[-2:] == ["error", "done"] and first(events, "error")["code"] == "INTERNAL_ERROR"
    assert "internal detail" not in response.text and "internal detail" in caplog.text
    assert app.state.services.turns.live_slots_free == MAX_LIVE_TURNS


# ---- request validation -----------------------------------------------------------------------


async def test_prompt_longer_than_2000_characters_is_refused_with_json(tmp_path):
    model = ScriptedModel([])
    app, _, _ = build_app(tmp_path, model=model)
    async with client_for(app) as client:
        accepted_length = await client.post("/api/chat/stream", json=chat_body("x" * 2000, force_replay=True))
        response = await client.post("/api/chat/stream", json=chat_body("x" * 2001))
    assert accepted_length.status_code == 200
    assert response.status_code == 422 and response.headers["content-type"] == "application/json"
    error = response.json()["error"]
    assert error["code"] == "VALIDATION_ERROR" and error["message"] == "The prompt is longer than 2000 characters."
    assert error["details"] == [{"field": "prompt", "rule": "string_too_long", "message": error["details"][0]["message"]}]
    assert "xxxx" not in response.text and model.requests == []  # the prompt is not echoed


@pytest.mark.parametrize(
    ("body", "field"),
    [
        (chat_body(""), "prompt"),
        (chat_body("   "), "prompt"),
        ({"prompt": CUSTOM}, "session_id"),
        (chat_body(session_id="short"), "session_id"),
        (chat_body(session_id="has spaces in it"), "session_id"),
        (chat_body(prompt_id="../../etc/passwd"), "prompt_id"),
        (chat_body(force_replay="perhaps"), "force_replay"),
    ],
)
async def test_invalid_fields_are_named(tmp_path, body, field):
    app, _, _ = build_app(tmp_path)
    async with client_for(app) as client:
        response = await client.post("/api/chat/stream", json=body)
    assert response.status_code == 422
    assert [detail["field"] for detail in response.json()["error"]["details"]] == [field]


async def test_body_must_be_json_and_small(tmp_path):
    app, _, _ = build_app(tmp_path)
    async with client_for(app) as client:
        not_json = await client.post("/api/chat/stream", content=b"{nope", headers={"content-type": "application/json"})
        a_list = await client.post("/api/chat/stream", json=[1, 2])
        form = await client.post("/api/chat/stream", data={"prompt": CUSTOM})
        huge = await client.post("/api/chat/stream", json=chat_body(extra="y" * 20_000))
    assert (not_json.status_code, not_json.json()["error"]["code"]) == (422, "VALIDATION_ERROR")
    assert a_list.status_code == 422
    assert (form.status_code, form.json()["error"]["code"]) == (415, "UNSUPPORTED_MEDIA_TYPE")
    assert (huge.status_code, huge.json()["error"]["code"]) == (413, "PAYLOAD_TOO_LARGE")


async def test_body_size_is_enforced_without_a_content_length(tmp_path):
    app, _, _ = build_app(tmp_path)
    exchange = await raw_request(
        app, "POST", "/api/chat/stream", headers={"content-type": "application/json"},
        body=json.dumps(chat_body(extra="y" * 20_000)).encode(),
    )
    assert exchange.status == 413


async def test_unknown_api_paths_and_methods_answer_in_the_api_error_shape(tmp_path):
    app, _, _ = build_app(tmp_path)
    async with client_for(app) as client:
        missing = await client.get("/api/nothing")
        wrong_method = await client.get("/api/chat/stream")
        delete = await client.delete("/api/config")
        docs = await client.get("/docs")
        openapi = await client.get("/openapi.json")
    assert (missing.status_code, missing.json()["error"]["code"]) == (404, "HTTP_404")
    assert wrong_method.status_code in (404, 405) and "error" in wrong_method.json()
    assert delete.status_code == 405 and delete.json()["error"]["code"] == "HTTP_405"
    assert docs.status_code == 404 and openapi.status_code == 404


# ---- rate limit ---------------------------------------------------------------------------------


async def test_chat_turns_are_limited_per_address_and_replays_count(tmp_path):
    settings = make_settings(tmp_path, chat_turns_per_minute=2)
    app, _, _ = build_app(tmp_path, model=None, settings=settings)
    visitor = {"X-Forwarded-For": "203.0.113.9"}
    hero = HERO_PROMPTS[0]
    async with client_for(app) as client:
        first_turn = await client.post("/api/chat/stream", json=chat_body(hero.prompt, force_replay=True), headers=visitor)
        second_turn = await client.post(f"{BASE}/api/chat/stream", json=chat_body(), headers=visitor)
        third_turn = await client.post("/api/chat/stream", json=chat_body(hero.prompt, force_replay=True), headers=visitor)
        other_visitor = await client.post("/api/chat/stream", json=chat_body(), headers={"X-Forwarded-For": "198.51.100.4"})
        config = await client.get("/api/config", headers=visitor)

    assert (first_turn.status_code, second_turn.status_code) == (200, 200)
    assert third_turn.status_code == 429 and third_turn.headers["content-type"] == "application/json"
    assert 1 <= int(third_turn.headers["retry-after"]) <= 61
    error = third_turn.json()["error"]
    assert error["code"] == "RATE_LIMITED" and error["retry_after_s"] == int(third_turn.headers["retry-after"])
    assert "203.0.113.9" not in third_turn.text
    assert other_visitor.status_code == 200 and config.status_code == 200
    for header, value in SECURITY_HEADERS.items():
        assert third_turn.headers[header] == value


async def test_questions_are_limited_per_address_per_day_without_stating_the_number(tmp_path):
    settings = make_settings(tmp_path, chat_turns_per_day=3, chat_turns_per_minute=50)
    app, _, _ = build_app(tmp_path, model=None, settings=settings)
    visitor = {"X-Forwarded-For": "203.0.113.9"}
    async with client_for(app) as client:
        allowed = [await client.post("/api/chat/stream", json=chat_body(), headers=visitor) for _ in range(3)]
        refused = await client.post("/api/chat/stream", json=chat_body(), headers=visitor)
        other_visitor = await client.post("/api/chat/stream", json=chat_body(), headers={"X-Forwarded-For": "198.51.100.4"})
        config = await client.get("/api/config", headers=visitor)

    assert [turn.status_code for turn in allowed] == [200, 200, 200]
    assert refused.status_code == 429
    error = refused.json()["error"]
    assert error["code"] == "DAILY_LIMIT_REACHED"
    assert error["message"] == "You have used all of today's questions."
    # The wait runs until the oldest of the day's questions is 24 hours old.
    assert 86_000 <= int(refused.headers["retry-after"]) <= 86_401
    assert error["retry_after_s"] == int(refused.headers["retry-after"])
    # The number is not told to the visitor: not in the refusal and not in the page's configuration.
    assert "3" not in error["message"] and "chat_turns_per_day" not in config.text
    assert other_visitor.status_code == 200 and config.status_code == 200
    for header, value in SECURITY_HEADERS.items():
        assert refused.headers[header] == value


async def test_a_question_refused_by_the_per_minute_limit_does_not_use_up_the_day(tmp_path):
    settings = make_settings(tmp_path, chat_turns_per_day=2, chat_turns_per_minute=1)
    app, _, _ = build_app(tmp_path, model=None, settings=settings)
    visitor = {"X-Forwarded-For": "203.0.113.9"}
    async with client_for(app) as client:
        first = await client.post("/api/chat/stream", json=chat_body(), headers=visitor)
        too_fast = [await client.post("/api/chat/stream", json=chat_body(), headers=visitor) for _ in range(5)]

    assert first.status_code == 200
    assert {turn.status_code for turn in too_fast} == {429}
    # Five refusals later the answer is still "too fast", not "the day is used up".
    assert {turn.json()["error"]["code"] for turn in too_fast} == {"RATE_LIMITED"}


async def test_the_daily_limit_can_be_switched_off(tmp_path):
    settings = make_settings(tmp_path, chat_turns_per_day=0, chat_turns_per_minute=50)
    app, _, _ = build_app(tmp_path, model=None, settings=settings)
    visitor = {"X-Forwarded-For": "203.0.113.9"}
    async with client_for(app) as client:
        turns = [await client.post("/api/chat/stream", json=chat_body(), headers=visitor) for _ in range(12)]
    assert {turn.status_code for turn in turns} == {200}


async def test_graph_requests_are_limited_per_address(tmp_path):
    settings = make_settings(tmp_path, mcp_requests_per_minute=1)
    app, _, _ = build_app(tmp_path, settings=settings)
    visitor = {"X-Forwarded-For": "203.0.113.9"}
    async with client_for(app) as client:
        statuses = [(await client.get("/api/graph", headers=visitor)).status_code for _ in range(2)]
    assert statuses == [200, 429]


# ---- static bundle ------------------------------------------------------------------------------


async def test_index_and_assets_are_served_with_the_right_caching_and_types(tmp_path, bundle):
    app, _, _ = build_app(tmp_path, static_dir=bundle)
    async with client_for(app) as client:
        index = await client.get("/")
        named_index = await client.get("/index.html")
        script = await client.get("/assets/app-3f9a1c.js")
        style = await client.get("/assets/app-3f9a1c.css")
        icon = await client.get("/favicon.svg")
        head = await client.head("/assets/app-3f9a1c.js")
        revalidated = await client.get("/", headers={"If-None-Match": index.headers["etag"]})

    assert index.status_code == 200 and index.headers["content-type"].startswith("text/html")
    assert index.headers["cache-control"] == "no-cache" and "One-ITU" in index.text
    assert named_index.text == index.text and named_index.headers["cache-control"] == "no-cache"
    assert script.headers["content-type"].startswith("text/javascript")
    assert script.headers["cache-control"] == "public, max-age=31536000, immutable"
    assert style.headers["content-type"].startswith("text/css") and "immutable" in style.headers["cache-control"]
    assert icon.headers["content-type"] == "image/svg+xml" and icon.headers["cache-control"] == "public, max-age=3600"
    assert head.status_code == 200 and head.content == b"" and head.headers["content-length"] == str(len(script.content))
    assert revalidated.status_code == 304 and revalidated.content == b""


@pytest.mark.parametrize(
    "target",
    [
        "/assets/", "/assets", "/missing.js",
        "/../outside.txt", "/assets/../../outside.txt", "/%2e%2e/outside.txt", "/..%2foutside.txt",
        "/assets/..%5c..%5coutside.txt", "//etc/passwd", "/.env", "/link.txt", "/assets/%00",
    ],
)
async def test_no_listing_no_traversal_no_hidden_files(tmp_path, bundle, target):
    app, _, _ = build_app(tmp_path, static_dir=bundle)
    exchange = await raw_request(app, "GET", target)
    assert exchange.status == 404
    assert b"outside the bundle" not in exchange.body and b"should-never-be-served" not in exchange.body
    assert b"app-3f9a1c" not in exchange.body  # no directory listing


async def test_missing_bundle_gives_a_plain_page_and_the_api_still_works(tmp_path):
    app, _, _ = build_app(tmp_path, static_dir=tmp_path / "does-not-exist")
    async with client_for(app) as client:
        page = await client.get("/")
        prefixed = await client.get(f"{BASE}/")
        asset = await client.get("/assets/app.js")
        health = await client.get("/health")
    assert page.status_code == 200 and "frontend has not been built" in page.text
    assert 'href="api/config"' in page.text  # relative links: correct under any base path
    assert prefixed.text == page.text and asset.status_code == 404 and health.status_code == 200


# ---- security headers, cookies, CORS ----------------------------------------------------------------


async def test_security_headers_are_on_every_kind_of_response(tmp_path, bundle):
    app, _, _ = build_app(tmp_path, static_dir=bundle, model=None)
    async with client_for(app) as client:
        responses = [
            await client.get("/"),
            await client.get("/assets/app-3f9a1c.js"),
            await client.get("/api/config"),
            await client.get("/health"),
            await client.get("/missing"),
            await client.get("/api/missing"),
            await client.get(BASE),
            await client.post("/api/chat/stream", json=chat_body()),
            await client.post("/api/chat/stream", json=chat_body("x" * 2001)),
            await client.options("/api/chat/stream", headers={"Origin": "https://dalibenj.com", "Access-Control-Request-Method": "POST"}),
        ]
    assert [response.status_code for response in responses] == [200, 200, 200, 200, 404, 404, 308, 200, 422, 200]
    for response in responses:
        for header, value in SECURITY_HEADERS.items():
            assert response.headers[header] == value, (response.url, header)
        assert "set-cookie" not in response.headers  # no cookies anywhere
        assert "server" not in response.headers and "x-powered-by" not in response.headers


async def test_cors_allows_only_the_configured_origin_and_only_on_api_paths(tmp_path, bundle):
    app, _, _ = build_app(tmp_path, static_dir=bundle, model=None)
    allowed, refused = {"Origin": "https://dalibenj.com"}, {"Origin": "https://evil.example"}
    preflight = {"Access-Control-Request-Method": "POST", "Access-Control-Request-Headers": "content-type"}
    async with client_for(app) as client:
        api_allowed = await client.get("/api/config", headers=allowed)
        api_prefixed = await client.get(f"{BASE}/api/config", headers=allowed)
        api_refused = await client.get("/api/config", headers=refused)
        stream_allowed = await client.post("/api/chat/stream", json=chat_body(), headers=allowed)
        preflight_allowed = await client.options("/api/chat/stream", headers={**allowed, **preflight})
        preflight_refused = await client.options("/api/chat/stream", headers={**refused, **preflight})
        page = await client.get("/", headers=allowed)
        health = await client.get("/health", headers=allowed)

    for response in (api_allowed, api_prefixed, stream_allowed, preflight_allowed):
        assert response.headers["access-control-allow-origin"] == "https://dalibenj.com"
        assert "access-control-allow-credentials" not in response.headers
    assert "POST" in preflight_allowed.headers["access-control-allow-methods"]
    assert api_refused.status_code == 200 and "access-control-allow-origin" not in api_refused.headers
    assert preflight_refused.status_code == 400 and "access-control-allow-origin" not in preflight_refused.headers
    for response in (page, health):
        assert "access-control-allow-origin" not in response.headers


async def test_a_rate_limited_response_is_readable_by_the_allowed_origin(tmp_path):
    settings = make_settings(tmp_path, chat_turns_per_minute=1)
    app, _, _ = build_app(tmp_path, model=None, settings=settings)
    headers = {"X-Forwarded-For": "203.0.113.9", "Origin": "https://dalibenj.com"}
    async with client_for(app) as client:
        await client.post("/api/chat/stream", json=chat_body(), headers=headers)
        limited = await client.post("/api/chat/stream", json=chat_body(), headers=headers)
    assert limited.status_code == 429 and limited.headers["access-control-allow-origin"] == "https://dalibenj.com"


# ---- base path ----------------------------------------------------------------------------------


@pytest.mark.parametrize("root_path", ["", BASE, "/demo"])
async def test_app_answers_with_and_without_the_prefix_stripped(tmp_path, bundle, root_path):
    settings = make_settings(tmp_path, root_path=root_path)
    app, _, _ = build_app(tmp_path, static_dir=bundle, model=None, settings=settings)
    prefixes = {"", BASE, root_path}
    async with client_for(app) as client:
        for prefix in sorted(prefixes):
            config = await client.get(f"{prefix}/api/config")
            tools = await client.get(f"{prefix}/api/tools")
            health = await client.get(f"{prefix}/health")
            index = await client.get(f"{prefix}/")
            script = await client.get(f"{prefix}/assets/app-3f9a1c.js")
            stream = await client.post(f"{prefix}/api/chat/stream", json=chat_body())
            assert [r.status_code for r in (config, tools, health, index, script, stream)] == [200] * 6, prefix
            assert config.json()["app"]["name"] == "One-ITU Intelligence Gateway"
            assert "One-ITU" in index.text and stream.headers["content-type"].startswith("text/event-stream")


@pytest.mark.parametrize("root_path", ["", BASE, "/demo"])
async def test_base_path_without_a_slash_redirects_inside_the_base_path(tmp_path, bundle, root_path):
    settings = make_settings(tmp_path, root_path=root_path)
    app, _, _ = build_app(tmp_path, static_dir=bundle, settings=settings)
    for base in sorted({BASE, root_path} - {""}):
        exchange = await raw_request(app, "GET", f"{base}?x=1")
        assert exchange.status == 308
        assert exchange.headers["location"] == f"{base}/?x=1"  # never "/" of the site, never an absolute URL
        followed = await raw_request(app, "GET", exchange.headers["location"])
        assert followed.status == 200 and b"One-ITU" in followed.body


async def test_root_path_setting_becomes_the_asgi_root_path():
    seen: list[dict] = []

    async def inner(scope, receive, send) -> None:
        seen.append(scope)

    await RootPathMiddleware(inner, root_path=BASE + "/")({"type": "http", "path": "/api/config", "root_path": ""}, None, None)
    await RootPathMiddleware(inner, root_path="")({"type": "http", "path": "/api/config", "root_path": ""}, None, None)
    assert [scope["root_path"] for scope in seen] == [BASE, ""]


async def test_no_other_path_redirects(tmp_path, bundle):
    app, _, _ = build_app(tmp_path, static_dir=bundle)
    for target in ("/api/config/", "/health/", f"{BASE}/api/tools/", "/assets"):
        exchange = await raw_request(app, "GET", target)
        assert exchange.status == 404 and "location" not in exchange.headers, target


# ---- the SSE transport -----------------------------------------------------------------------------


async def test_stream_headers_and_start_time(tmp_path):
    app, _, _ = build_app(tmp_path, model=SlowModel(0.8))
    exchange = await raw_request(app, "POST", f"{BASE}/api/chat/stream", **json_post(chat_body()))

    assert exchange.status == 200
    assert exchange.headers["content-type"] == "text/event-stream; charset=utf-8"
    assert exchange.headers["cache-control"] == "no-cache, no-transform"
    assert exchange.headers["x-accel-buffering"] == "no"
    assert "content-length" not in exchange.headers and "set-cookie" not in exchange.headers
    first_at, first_chunk = exchange.chunks[0]
    assert first_chunk.startswith(b"event: meta\n") and first_at < 0.5  # REQ-PF-004, while the model is still thinking
    assert exchange.chunks[-1][0] >= 0.8
    events = parse_sse(exchange.body.decode())
    assert types_of(events)[0] == "meta" and types_of(events)[-1] == "done"


async def test_keep_alive_comments_are_sent_while_nothing_else_is(tmp_path):
    app, _, _ = build_app(tmp_path, model=SlowModel(0.4), ping_interval_s=0.1)
    exchange = await raw_request(app, "POST", "/api/chat/stream", **json_post(chat_body()))
    pings = [chunk for _, chunk in exchange.chunks if chunk == b": ping\n\n"]
    assert 2 <= len(pings) <= 5
    events = parse_sse(exchange.body.decode())  # comments do not disturb the event stream
    assert answer_text(events) == "Nothing to report." and types_of(events)[-1] == "done"


async def test_client_disconnect_stops_the_turn_and_frees_its_slot(tmp_path):
    model = SlowModel(30.0)
    app, _, _ = build_app(tmp_path, model=model, max_live_turns=1)
    exchange = await raw_request(
        app, "POST", "/api/chat/stream", **json_post(chat_body()),
        disconnect_when=lambda chunk: chunk.startswith(b"event: status"), timeout_s=5.0,
    )
    assert model.cancelled is True
    assert b"event: done" not in exchange.body
    assert app.state.services.turns.live_slots_free == 1

    app.state.services.turns._model = ScriptedModel([answer("Nothing to report.")])
    _, events = await run_turn(app, CUSTOM)  # the slot is usable again
    assert "QUEUED" not in [status["code"] for status in all_of(events, "status")]
    assert answer_text(events) == "Nothing to report."


# ---- secrets and privacy ------------------------------------------------------------------------


async def test_api_key_is_absent_from_every_response_and_log_record(tmp_path, bundle, caplog):
    def provider(request: httpx.Request) -> httpx.Response:
        assert request.headers["authorization"] == f"Bearer {SECRET_KEY}"  # the key does reach the provider
        return httpx.Response(401, json={"error": {"message": f"Incorrect API key provided: {SECRET_KEY}"}})

    settings = make_settings(tmp_path)
    model = OpenAICompatibleChat(
        base_url=settings.llm_base_url, model=settings.llm_model, api_key=settings.llm_api_key,
        timeout_s=2.0, transport=httpx.MockTransport(provider),
    )
    app, _, _ = build_app(tmp_path, model=model, settings=settings, static_dir=bundle)
    hero = HERO_PROMPTS[0]
    captured: list[str] = []
    with caplog.at_level(logging.DEBUG):
        async with client_for(app) as client:
            for path in ("/", "/api/config", "/api/tools", "/api/graph", "/health", "/api/missing"):
                response = await client.get(path)
                captured.append(response.text + repr(response.headers))
            for body in (chat_body(), chat_body(hero.prompt, prompt_id=hero.id), chat_body("x" * 2001)):
                response = await client.post("/api/chat/stream", json=body)
                captured.append(response.text + repr(response.headers))
            captured.append((await client.get("/api/config")).text)
    await model.aclose()

    everything = "\n".join(captured)
    assert "LLM_AUTH_FAILED" in everything  # the failure itself is reported
    for secret in (SECRET_KEY, "sk-test", "Incorrect API key"):
        assert secret not in everything
        assert secret not in caplog.text
    for record in caplog.records:
        assert SECRET_KEY not in repr(record.args) and SECRET_KEY not in str(record.exc_info)
    assert "llm_api_key" not in everything and "llm_base_url" not in everything


async def test_logs_carry_no_prompt_text_and_no_client_address(tmp_path, caplog):
    model = ScriptedModel([tool_round(RESOLVE), answer(GOOD_ANSWER)])
    app, _, _ = build_app(tmp_path, model=model)
    prompt = "A private question about zanzibar-7731 spectrum plans"
    with caplog.at_level(logging.DEBUG):
        _, events = await run_turn(app, prompt, headers={"X-Forwarded-For": "203.0.113.77"})
    assert first(events, "meta")["prompt"] == prompt  # the browser gets its own prompt back
    assert "turn " in caplog.text and "mode=LIVE" in caplog.text
    for private in ("zanzibar-7731", "203.0.113.77", "identified for IMT"):
        assert private not in caplog.text


# ---- load limits: repeated prefix, open streams, read endpoints, health probe ------------------------


@pytest.mark.parametrize("root_path", ["", BASE, "/demo"])
async def test_a_repeated_base_path_is_not_an_address_and_cannot_pass_the_rate_limit(tmp_path, root_path):
    """The limiter and the router must see the same path: a doubled or tripled prefix is 404, never a served turn."""
    settings = make_settings(tmp_path, root_path=root_path, chat_turns_per_minute=2, mcp_requests_per_minute=1)
    app, gateway, _ = build_app(tmp_path, model=None, settings=settings)
    visitor = {"X-Forwarded-For": "203.0.113.9"}
    prefixes = sorted({BASE, root_path} - {""})
    repeated = [first_prefix + second for first_prefix in prefixes for second in prefixes]
    repeated += [BASE * 3, BASE + "/" + BASE.strip("/") + "/" + BASE.strip("/")]
    async with client_for(app) as client:
        for prefix in repeated:
            for _ in range(4):
                turn = await client.post(f"{prefix}/api/chat/stream", json=chat_body(), headers=visitor)
                graph = await client.get(f"{prefix}/api/graph", headers=visitor)
                assert (turn.status_code, graph.status_code) == (404, 404), prefix
                assert turn.json()["error"]["code"] == "HTTP_404"
            for path in ("/api/config", "/health", "/", ""):
                assert (await client.get(f"{prefix}{path}")).status_code == 404, (prefix, path)
        # The 404s used none of the visitor's allowance, and the single prefix is still limited.
        statuses = [
            (await client.post(f"{BASE}/api/chat/stream", json=chat_body(), headers=visitor)).status_code for _ in range(3)
        ]
        graphs = [(await client.get(f"{BASE}/api/graph", headers=visitor)).status_code for _ in range(2)]
    assert statuses == [200, 200, 429] and graphs == [200, 429]
    assert len(gateway.calls) == 1  # one graph call reached MCP


async def test_open_chat_streams_are_capped_in_every_mode_and_the_slot_comes_back(tmp_path):
    """Replays cost no tokens but hold memory: beyond `max_streams` the answer is 503 with Retry-After."""
    app, _, _ = build_app(tmp_path, model=SlowModel(30.0), max_streams=2, ping_interval_s=0.05)
    hero = HERO_PROMPTS[0]
    streams = app.state.services.streams
    refused: list[httpx.Response] = []

    async def hold_a_stream() -> None:
        await raw_request(
            app, "POST", "/api/chat/stream", **json_post(chat_body()),  # LIVE, waiting for the slow model
            disconnect_when=lambda chunk: release.is_set(), timeout_s=20.0,
        )

    release = anyio.Event()
    async with anyio.create_task_group() as group:
        group.start_soon(hold_a_stream)
        group.start_soon(hold_a_stream)
        with anyio.fail_after(5):
            while streams.open < 2:
                await anyio.sleep(0.01)
        async with client_for(app) as client:
            refused.append(await client.post("/api/chat/stream", json=chat_body(hero.prompt, force_replay=True)))
            refused.append(await client.post(f"{BASE}/api/chat/stream", json=chat_body()))
            config = await client.get("/api/config")
        release.set()

    for response in refused:
        assert response.status_code == 503 and response.headers["retry-after"] == "5"
        assert response.json()["error"]["code"] == "SERVER_BUSY"
        assert response.headers["content-security-policy"] == DEFAULT_CSP
    assert config.status_code == 200
    assert streams.open == 0
    response, events = await run_turn(app, hero.prompt, prompt_id=hero.id, force_replay=True)
    assert response.status_code == 200 and types_of(events)[-1] == "done" and streams.open == 0


async def test_a_request_refused_before_the_stream_starts_takes_no_stream_slot(tmp_path):
    app, _, _ = build_app(tmp_path, model=None, max_streams=1)
    async with client_for(app) as client:
        for _ in range(3):
            assert (await client.post("/api/chat/stream", json=chat_body("x" * 2001))).status_code == 422
        assert (await client.post("/api/chat/stream", json=chat_body())).status_code == 200
    assert app.state.services.streams.open == 0


def test_the_server_accepts_more_connections_than_stream_slots(monkeypatch):
    import web_app.__main__ as entry
    from web_app.main import MAX_STREAMS

    seen: dict = {}
    monkeypatch.setattr(entry, "create_app", lambda: "app")
    monkeypatch.setattr(entry.uvicorn, "run", lambda app, **options: seen.update(options, app=app))
    entry.main()
    assert seen["app"] == "app" and seen["limit_concurrency"] > MAX_STREAMS >= 10  # REQ-PF-005 needs 10 streams


async def test_config_tools_and_health_have_a_generous_limit_and_direct_probes_have_none(tmp_path):
    from web_app.main import READ_REQUESTS_PER_MINUTE

    app, _, _ = build_app(tmp_path, model=None)
    visitor = {"X-Forwarded-For": "203.0.113.9"}
    async with client_for(app) as client:
        for path in ("/api/config", f"{BASE}/api/tools", "/health"):
            address = {"X-Forwarded-For": f"203.0.113.{len(path)}"}
            statuses = [(await client.get(path, headers=address)).status_code for _ in range(READ_REQUESTS_PER_MINUTE + 1)]
            assert statuses == [200] * READ_REQUESTS_PER_MINUTE + [429], path
        # The container's own health check has no X-Forwarded-For: it is never limited.
        probes = [(await client.get("/health")).status_code for _ in range(READ_REQUESTS_PER_MINUTE + 5)]
        page = await client.get("/", headers=visitor)
    assert set(probes) == {200} and page.status_code == 200


async def test_health_asks_the_mcp_server_at_most_once_per_cache_period(tmp_path):
    probes = 0

    async def counted_health() -> dict:
        nonlocal probes
        probes += 1
        return {"status": "ok", "corpus": {"ok": True}}

    app, gateway, _ = build_app(tmp_path, model=None, mcp_health=counted_health, health_cache_s=0.2)
    async with client_for(app) as client:
        async with anyio.create_task_group() as group:  # concurrent requests share one probe
            for _ in range(20):
                group.start_soon(client.get, "/health")
        bodies = [(await client.get("/health")).json() for _ in range(5)]
        assert (gateway.list_calls, probes) == (1, 1)
        assert all(body["status"] == "ok" and body["mcp"]["reachable"] for body in bodies)

        gateway.down = True  # the cached answer is served until it expires, then the outage shows
        assert (await client.get("/health")).status_code == 200
        await anyio.sleep(0.25)
        degraded = await client.get("/health")
        assert degraded.status_code == 503 and degraded.json()["mcp"]["reachable"] is False

        gateway.down = False
        await anyio.sleep(0.25)
        assert (await client.get("/health")).status_code == 200
    assert (gateway.list_calls, probes) == (2, 2)
