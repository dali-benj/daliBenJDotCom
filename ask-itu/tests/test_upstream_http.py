"""Outbound HTTP client tests: allowlist, timeout, single retry, tolerant parsing, sanitized errors.

REQ-PF-003 (10 s timeout, at most one retry), REQ-QA-006 (outbound allowlist, no raw upstream text),
REQ-SW-001 (never trust Content-Type). No network: every request is answered by a mock transport.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import anyio
import httpx
import pytest

from mcp_server.upstream.http import (
    DATA360_HOST,
    DATAHUB_HOST,
    DATATRACKER_HOST,
    UpstreamClient,
    UpstreamError,
    allowed_hosts,
)
from one_itu_common.config import load_settings

pytestmark = pytest.mark.anyio

FIXTURES = Path(__file__).resolve().parent / "fixtures"
URL = f"https://{DATATRACKER_HOST}/api/v1/group/group/"
SECRET_BODY = b"TypeError: secret stack trace at /srv/app/handler.js:42"


class Recorder:
    """Mock transport handler that counts requests and answers with `respond`."""

    def __init__(self, respond: Callable[[httpx.Request], httpx.Response]) -> None:
        self.respond = respond
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return self.respond(request)


def client_for(handler: Callable, *, mode: str = "auto", timeout_s: float | None = None) -> UpstreamClient:
    settings = load_settings()
    if timeout_s is not None:
        settings = replace(settings, http_timeout_s=timeout_s)
    return UpstreamClient(settings, allowed_hosts(mode), transport=httpx.MockTransport(handler), retry_delay_s=0)


def ok(payload: object = None) -> Callable[[httpx.Request], httpx.Response]:
    return lambda request: httpx.Response(200, content=json.dumps(payload if payload is not None else {"ok": True}).encode())


# ---- allowlist -----------------------------------------------------------------------


def test_allowlist_holds_the_two_srs_hosts_and_the_mirror_only_when_opted_in():
    assert allowed_hosts("datahub") == {DATAHUB_HOST, DATATRACKER_HOST}
    assert allowed_hosts("auto") == {DATAHUB_HOST, DATATRACKER_HOST, DATA360_HOST}
    assert allowed_hosts("data360") == {DATAHUB_HOST, DATATRACKER_HOST, DATA360_HOST}
    assert allowed_hosts("anything else") == {DATAHUB_HOST, DATATRACKER_HOST}


@pytest.mark.parametrize(
    "url",
    [
        "https://example.com/data",
        "https://datatracker.ietf.org.example.com/api/v1/",
        "https://evil.example/?next=datatracker.ietf.org",
        "https://169.254.169.254/latest/meta-data/",
        "https://localhost/admin",
        f"http://{DATATRACKER_HOST}/api/v1/",  # allowlisted host, but not HTTPS
    ],
)
async def test_disallowed_url_is_refused_before_any_request_is_sent(url: str):
    recorder = Recorder(ok())
    client = client_for(recorder)
    with pytest.raises(UpstreamError) as caught:
        await client.get_json(url)
    await client.aclose()
    assert caught.value.kind == "host_not_allowed"
    assert recorder.requests == []


async def test_strict_datahub_mode_refuses_the_world_bank_host():
    recorder = Recorder(ok())
    client = client_for(recorder, mode="datahub")
    with pytest.raises(UpstreamError) as caught:
        await client.post_json(f"https://{DATA360_HOST}/data360/metadata", {"query": ""})
    await client.aclose()
    assert caught.value.kind == "host_not_allowed"
    assert recorder.requests == []


@pytest.mark.parametrize("target", ["https://evil.example/collect", f"http://{DATATRACKER_HOST}/api/v1/group/group/"])
async def test_redirect_to_a_disallowed_url_is_not_followed(target: str):
    recorder = Recorder(lambda request: httpx.Response(302, headers={"location": target}))
    client = client_for(recorder)
    with pytest.raises(UpstreamError) as caught:
        await client.get_json(URL)
    await client.aclose()
    assert caught.value.kind == "host_not_allowed"
    assert [str(r.url) for r in recorder.requests] == [URL]  # the redirect target never received a request


async def test_redirect_inside_the_allowlist_is_followed():
    def respond(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/group/group":
            return httpx.Response(301, headers={"location": URL})
        return httpx.Response(200, content=b'{"objects": []}')

    recorder = Recorder(respond)
    client = client_for(recorder)
    assert await client.get_json(URL.rstrip("/")) == {"objects": []}
    await client.aclose()
    assert len(recorder.requests) == 2


# ---- request shape -------------------------------------------------------------------


async def test_request_carries_the_configured_user_agent_and_accepts_json():
    recorder = Recorder(ok())
    client = client_for(recorder)
    await client.get_json(URL, {"limit": "5"})
    await client.post_json(f"https://{DATA360_HOST}/data360/metadata", {"query": "x"})
    await client.aclose()
    get, post = recorder.requests
    assert get.headers["user-agent"] == load_settings().http_user_agent
    assert get.headers["accept"] == "application/json"
    assert dict(get.url.params) == {"limit": "5"}
    assert post.method == "POST" and json.loads(post.content) == {"query": "x"}


# ---- retry and timeout ---------------------------------------------------------------


@pytest.mark.parametrize("status", [500, 502, 503])
async def test_server_error_is_retried_once_then_reported(status: int):
    recorder = Recorder(lambda request: httpx.Response(status, content=SECRET_BODY))
    client = client_for(recorder)
    with pytest.raises(UpstreamError) as caught:
        await client.get_json(URL)
    await client.aclose()
    assert (caught.value.kind, caught.value.status) == ("server_error", status)
    assert len(recorder.requests) == 2


async def test_connection_error_is_retried_once_then_reported():
    def respond(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("simulated", request=request)

    recorder = Recorder(respond)
    client = client_for(recorder)
    with pytest.raises(UpstreamError) as caught:
        await client.get_json(URL)
    await client.aclose()
    assert caught.value.kind == "network"
    assert len(recorder.requests) == 2


async def test_second_attempt_can_succeed():
    answers = iter([httpx.Response(503, content=b"busy"), httpx.Response(200, content=b'{"value": 1}')])
    recorder = Recorder(lambda request: next(answers))
    client = client_for(recorder)
    assert await client.get_json(URL) == {"value": 1}
    await client.aclose()
    assert len(recorder.requests) == 2


@pytest.mark.parametrize(("status", "kind"), [(400, "rejected"), (401, "refused"), (403, "refused"), (404, "rejected"), (417, "rejected"), (429, "rate_limited")])
async def test_client_error_is_not_retried(status: int, kind: str):
    recorder = Recorder(lambda request: httpx.Response(status, content=SECRET_BODY))
    client = client_for(recorder)
    with pytest.raises(UpstreamError) as caught:
        await client.get_json(URL)
    await client.aclose()
    assert (caught.value.kind, caught.value.status) == (kind, status)
    assert len(recorder.requests) == 1


async def test_timeout_reported_by_httpx_is_not_retried():
    def respond(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("simulated", request=request)

    recorder = Recorder(respond)
    client = client_for(recorder)
    with pytest.raises(UpstreamError) as caught:
        await client.get_json(URL)
    await client.aclose()
    assert caught.value.kind == "timeout"
    assert len(recorder.requests) == 1


async def test_whole_request_is_bounded_by_the_configured_timeout():
    calls = []

    async def slow(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        await anyio.sleep(5)
        return httpx.Response(200, content=b"{}")

    client = client_for(slow, timeout_s=0.05)
    with anyio.fail_after(2), pytest.raises(UpstreamError) as caught:
        await client.get_json(URL)
    await client.aclose()
    assert caught.value.kind == "timeout"
    assert len(calls) == 1


def test_default_timeout_is_ten_seconds():
    assert load_settings().http_timeout_s == 10.0


# ---- parsing -------------------------------------------------------------------------


async def test_body_with_byte_order_mark_and_crlf_is_parsed():
    recording = json.loads((FIXTURES / "datahub/worldbank_data360/portal_latest_IT_NET_USER_KEN_bom_crlf.json").read_text("utf-8"))
    body = recording["body_text"]
    assert body.startswith("\ufeff") and "\r\n" in body  # as recorded from the live API
    client = client_for(lambda request: httpx.Response(200, content=body.encode("utf-8")))
    rows = await client.get_json(f"https://{DATA360_HOST}/data360/data")
    await client.aclose()
    assert rows[0]["INDICATOR"] == "IT_NET_USER" and rows[0]["REF_AREA"] == "KEN"


async def test_json_is_parsed_whatever_the_content_type_says():
    client = client_for(lambda request: httpx.Response(200, content=b'[{"codeID": 11624}]', headers={"content-type": "text/html"}))
    assert await client.get_json(f"https://{DATAHUB_HOST}/v2/dictionaries/getbyid/11624") == [{"codeID": 11624}]
    await client.aclose()


@pytest.mark.parametrize(
    "body",
    [
        b"Cannot set properties of undefined (setting 'availableCountries')",
        b"<!DOCTYPE html><html><body>maintenance</body></html>",
        b"",
        b'{"value": [',
        b"\xff\xfe\x00garbage",
    ],
)
async def test_body_that_is_not_json_is_unparseable_even_with_a_json_content_type(body: bytes):
    recorder = Recorder(lambda request: httpx.Response(200, content=body, headers={"content-type": "application/json"}))
    client = client_for(recorder)
    with pytest.raises(UpstreamError) as caught:
        await client.get_json(URL)
    await client.aclose()
    assert caught.value.kind == "unparseable"
    assert len(recorder.requests) == 1


@pytest.mark.parametrize("kind", ["host_not_allowed", "timeout", "network", "refused", "rate_limited", "rejected", "server_error", "unparseable"])
def test_error_text_is_a_fixed_phrase(kind: str):
    error = UpstreamError(kind, DATAHUB_HOST, status=500)
    assert str(error) == f"{DATAHUB_HOST}: {error.reason}"
    assert len(error.reason) < 80


async def test_error_never_carries_the_upstream_body():
    client = client_for(lambda request: httpx.Response(500, content=SECRET_BODY))
    with pytest.raises(UpstreamError) as caught:
        await client.get_json(URL)
    await client.aclose()
    shown = f"{caught.value} {caught.value.reason} {caught.value.args}"
    assert "secret" not in shown and "/srv/app" not in shown and "TypeError" not in shown
