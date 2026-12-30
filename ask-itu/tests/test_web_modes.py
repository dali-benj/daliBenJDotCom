"""LIVE versus CACHED_REPLAY, the daily ceiling and the replay store (REQ-FN-404, REQ-QA-004, ADR-007, ADR-008)."""

from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import replace

import anyio
import pytest

from one_itu_common.db import RuntimeDB
from test_web_support import (
    FakeGateway,
    ScriptedModel,
    all_of,
    answer,
    answer_text,
    build_app,
    client_for,
    first,
    make_settings,
    run_turn,
    tool_round,
    types_of,
)
from web_app.budget import LlmGate, UsageLedger
from web_app.hero_prompts import HERO_PROMPTS
from web_app.llm_adapter import (
    LLMAuthError,
    LLMMalformedResponseError,
    LLMRequestRejectedError,
    LLMUnavailableError,
    Usage,
)
from web_app.replays import SEED_DIR, ReplayStore, Transcript, build_transcript
from web_app.turns import MAX_LIVE_TURNS, ChatTurn

pytestmark = pytest.mark.anyio

HERO = HERO_PROMPTS[0]
CUSTOM = "What is the allocation at 26 GHz?"
RESOLVE = ("resolve_rr_footnote", {"footnote_ids": ["5.430A", "5.431"]})
GOOD_ANSWER = "The band is identified for IMT in Region 1 [[RR 5.430A]]."


def seed_document(prompt_id: str) -> dict:
    return json.loads((SEED_DIR / f"{prompt_id}.json").read_text(encoding="utf-8"))


def assert_replay_of(events, hero, reason: str) -> None:
    stored = seed_document(hero.id)
    meta = [data for kind, data in events if kind == "meta"][-1]
    assert meta["mode"] == "CACHED_REPLAY" and meta["prompt_id"] == hero.id
    assert meta["replay"] == {"captured_at_utc": stored["captured_at_utc"], "synthesis": "scripted", "reason": reason}
    stored_answer = "".join(event["data"]["text"] for event in stored["events"] if event["type"] == "answer_token")
    assert answer_text(events) == stored_answer
    assert types_of(events)[-2:] == ["citations", "done"]
    done = first(events, "done")
    assert done["mode"] == "CACHED_REPLAY" and done["usage"] is None


# ---- the three hero prompts -----------------------------------------------------------------


def test_hero_prompts_cover_the_required_cases():
    assert len(HERO_PROMPTS) >= 3 and len({hero.id for hero in HERO_PROMPTS}) == len(HERO_PROMPTS)
    assert HERO.is_hero and set(HERO.suites) == {"A", "B", "C"}
    assert [hero.is_hero for hero in HERO_PROMPTS[1:]] == [False] * (len(HERO_PROMPTS) - 1)
    planned = {step.tool for hero in HERO_PROMPTS for round_ in hero.plan for step in round_}
    assert {"resolve_rr_footnote", "search_itu_liaison_statements", "get_conflict_subgraph"} <= planned
    assert any("footnote" in hero.prompt.casefold() for hero in HERO_PROMPTS)
    assert any("liaison" in hero.prompt.casefold() for hero in HERO_PROMPTS)


@pytest.mark.parametrize("hero", HERO_PROMPTS, ids=lambda hero: hero.id)
def test_shipped_transcripts_are_validated_replays_of_the_current_prompts(hero):
    transcript = Transcript.from_document(seed_document(hero.id))
    assert transcript.prompt == hero.prompt and transcript.synthesis == "scripted"
    kinds = [event["type"] for event in transcript.events]
    assert kinds[-1] == "citations" and "meta" not in kinds and "done" not in kinds
    citations = transcript.events[-1]["data"]
    assert citations["validated"] is True and citations["anchors"] and not citations["removed"]
    results = [event["data"] for event in transcript.events if event["type"] == "tool_result"]
    assert results and not any(result["is_error"] for result in results)
    assert {result["suite"] for result in results} == set(hero.suites)
    assert transcript.tool_calls == sum(len(round_) for round_ in hero.plan)


# ---- replay reasons -------------------------------------------------------------------------


@pytest.mark.parametrize("hero", HERO_PROMPTS, ids=lambda hero: hero.id)
async def test_no_api_key_replays_every_hero_prompt(tmp_path, hero):
    app, gateway, _ = build_app(tmp_path, model=None)
    _, events = await run_turn(app, hero.prompt, prompt_id=hero.id)

    assert_replay_of(events, hero, "NO_API_KEY")
    assert types_of(events)[0] == "meta" and len(all_of(events, "meta")) == 1
    notice = next(status for status in all_of(events, "status") if status["code"] == "NO_API_KEY")
    assert notice["level"] == "warning" and notice["source"] == "LLM" and "cached replay" in notice["message"]
    assert first(events, "done")["tool_calls"] == len(all_of(events, "tool_start")) > 0
    assert gateway.calls == []  # a replay calls nothing


async def test_requested_replay_runs_even_when_the_model_is_available(tmp_path):
    model = ScriptedModel([])
    app, _, _ = build_app(tmp_path, model=model)
    _, events = await run_turn(app, HERO.prompt, prompt_id=HERO.id, force_replay=True)
    assert_replay_of(events, HERO, "REQUESTED")
    assert model.requests == []
    assert all_of(events, "graph_update")  # the hero replay carries the conflict graph


async def test_hero_prompt_matches_by_text_without_an_id(tmp_path):
    app, _, _ = build_app(tmp_path, model=None)
    _, events = await run_turn(app, "  " + HERO.prompt.upper() + "  ")
    assert first(events, "meta")["prompt_id"] == HERO.id and first(events, "meta")["replay"] is not None


async def test_edited_hero_prompt_is_a_custom_prompt(tmp_path):
    app, _, _ = build_app(tmp_path, model=None)
    _, events = await run_turn(app, HERO.prompt + " And Tunisia?", prompt_id=HERO.id)
    meta = first(events, "meta")
    assert meta["prompt_id"] is None and meta["replay"] is None


async def test_custom_prompt_without_a_model_gets_a_polite_notice_not_an_error(tmp_path):
    settings = make_settings(tmp_path, llm_api_key="")
    app, gateway, _ = build_app(tmp_path, model=None, settings=settings)
    response, events = await run_turn(app, CUSTOM)

    assert response.status_code == 200
    assert "error" not in types_of(events)
    meta = first(events, "meta")
    assert meta["mode"] == "CACHED_REPLAY" and meta["replay"] is None and meta["model"] is None
    status = first(events, "status")
    assert (status["level"], status["source"], status["code"]) == ("warning", "LLM", "NO_API_KEY")
    text = answer_text(events)
    assert "not available" in text and "preloaded prompts" in text and settings.public_mcp_url in text
    citations = first(events, "citations")
    assert (citations["validated"], citations["anchors"], citations["unanchored"], citations["removed"]) == (True, [], [], [])
    assert first(events, "done")["tool_calls"] == 0 and gateway.calls == []


@pytest.mark.parametrize("failure", [LLMUnavailableError("timeout"), LLMAuthError("status 401"), LLMMalformedResponseError("no choices")])
async def test_provider_failure_before_any_answer_token_switches_to_replay(tmp_path, failure):
    model = ScriptedModel([tool_round(RESOLVE), failure])
    app, _, _ = build_app(tmp_path, model=model)
    _, events = await run_turn(app, HERO.prompt, prompt_id=HERO.id)

    metas = all_of(events, "meta")
    assert [meta["mode"] for meta in metas] == ["LIVE", "CACHED_REPLAY"]
    assert metas[0]["turn_id"] == metas[1]["turn_id"]
    assert_replay_of(events, HERO, "PROVIDER_UNREACHABLE")
    kinds = types_of(events)
    second_meta = [i for i, kind in enumerate(kinds) if kind == "meta"][1]
    assert "answer_token" not in kinds[:second_meta]  # nothing of the failed attempt was shown as an answer
    failure_status = next(status for status in all_of(events, "status") if status["code"] == failure.code)
    assert failure_status["level"] == "error" and failure_status["source"] == "LLM"
    assert str(failure) not in json.dumps(events)  # provider text never reaches the browser
    call_ids = [start["call_id"] for start in all_of(events, "tool_start")]
    assert call_ids[0] == "c1" and all(call_id.startswith("rc") for call_id in call_ids[1:])
    assert len(set(call_ids)) == len(call_ids)
    assert {item["call_id"] for item in first(events, "citations")["anchors"]} <= set(call_ids[1:])
    assert first(events, "done")["tool_calls"] == len(call_ids)


async def test_provider_failure_on_a_custom_prompt_ends_with_a_notice(tmp_path):
    model = ScriptedModel([LLMUnavailableError("connection refused")])
    app, _, _ = build_app(tmp_path, model=model)
    _, events = await run_turn(app, CUSTOM)
    assert [meta["mode"] for meta in all_of(events, "meta")] == ["LIVE", "CACHED_REPLAY"]
    assert "error" not in types_of(events) and "did not answer" in answer_text(events)
    assert first(events, "done")["mode"] == "CACHED_REPLAY"


async def test_after_a_provider_failure_new_turns_skip_the_model_until_the_cooldown_ends(tmp_path):
    model = ScriptedModel([LLMUnavailableError("timeout"), answer("Nothing to report.")])
    app, _, _ = build_app(tmp_path, model=model)
    await run_turn(app, CUSTOM)

    async with client_for(app) as client:
        config = (await client.get("/api/config")).json()
    assert config["llm"] == {"available": False, "model": "fake-model-1", "reason": "PROVIDER_UNREACHABLE"}
    _, events = await run_turn(app, HERO.prompt, prompt_id=HERO.id)
    assert_replay_of(events, HERO, "PROVIDER_UNREACHABLE")
    assert len(model.requests) == 1  # the second turn did not wait for another timeout

    app.state.services.gate.report_success()
    _, events = await run_turn(app, CUSTOM)
    assert first(events, "meta")["mode"] == "LIVE" and answer_text(events) == "Nothing to report."


async def test_a_turn_that_starts_during_the_cooldown_names_the_degraded_llm(tmp_path):
    """REQ-UI-006: the banner needs a status event. The failed turn reported the failure; later turns must too."""
    model = ScriptedModel([LLMUnavailableError("timeout")])
    app, _, _ = build_app(tmp_path, model=model)
    await run_turn(app, CUSTOM)

    for prompt, prompt_id in ((HERO.prompt, HERO.id), (CUSTOM, None)):
        _, events = await run_turn(app, prompt, prompt_id=prompt_id)
        assert [meta["mode"] for meta in all_of(events, "meta")] == ["CACHED_REPLAY"]
        llm = [status for status in all_of(events, "status") if status["source"] == "LLM"]
        assert [(status["level"], status["code"]) for status in llm] == [("warning", "PROVIDER_UNREACHABLE")]
        assert "did not answer" in llm[0]["message"]
        assert types_of(events).index("status") == 1  # right after meta, before any replayed event
    assert len(model.requests) == 1


async def test_a_failure_inside_the_turn_is_reported_once_and_the_notice_says_what_happened(tmp_path):
    model = ScriptedModel([tool_round(RESOLVE), LLMUnavailableError("timeout")])
    app, _, _ = build_app(tmp_path, model=model)
    _, events = await run_turn(app, CUSTOM)

    llm = [status for status in all_of(events, "status") if status["source"] == "LLM" and status["level"] != "info"]
    assert [(status["level"], status["code"]) for status in llm] == [("error", "LLM_UNREACHABLE")]
    text = answer_text(events)
    assert "no answer could be written for this turn" in text and "was not sent" not in text  # the prompt was sent
    assert first(events, "done")["tool_calls"] == 1

    _, events = await run_turn(app, HERO.prompt, prompt_id=HERO.id)  # during the cooldown: a plain replay
    assert "was not sent" not in answer_text(events)
    _, events = await run_turn(app, CUSTOM)                          # during the cooldown: never sent
    assert "this custom question was not sent to it" in answer_text(events)


async def test_a_requested_replay_is_not_reported_as_a_degradation(tmp_path):
    app, _, _ = build_app(tmp_path, model=ScriptedModel([]))
    _, events = await run_turn(app, HERO.prompt, prompt_id=HERO.id, force_replay=True)
    assert_replay_of(events, HERO, "REQUESTED")
    assert [status for status in all_of(events, "status") if status["source"] == "LLM"] == []


async def test_notices_do_not_claim_that_the_mcp_endpoint_is_up(tmp_path):
    """The web app does not probe the endpoint before it writes the notice, so it must not state its health."""
    app, _, _ = build_app(tmp_path, gateway=FakeGateway(down=True), model=None)
    for prompt, prompt_id in ((HERO.prompt, HERO.id), (CUSTOM, None)):
        _, events = await run_turn(app, prompt, prompt_id=prompt_id)
        said = " ".join(status["message"] for status in all_of(events, "status"))
        assert "is live" not in said
        if prompt_id is None:  # the custom prompt gets the notice as its answer; a replayed answer is recorded text
            notice = answer_text(events)
            assert "is live" not in notice and "does not depend on the hosted model" in notice


def test_provider_cooldown_expires(tmp_path):
    gate = LlmGate(configured=True, ledger=UsageLedger(None, make_settings(tmp_path)), cooldown_s=0.05)
    assert gate.unavailable_reason() is None
    gate.report_failure()
    assert gate.unavailable_reason() == "PROVIDER_UNREACHABLE"
    time.sleep(0.06)
    assert gate.unavailable_reason() is None


async def test_a_rejected_request_does_not_start_the_cooldown(tmp_path):
    model = ScriptedModel([LLMRequestRejectedError("status 400"), answer("Nothing to report.")])
    app, _, _ = build_app(tmp_path, model=model)
    _, events = await run_turn(app, CUSTOM)
    assert "LLM_REQUEST_REJECTED" in [status["code"] for status in all_of(events, "status")]
    _, events = await run_turn(app, CUSTOM)
    assert first(events, "meta")["mode"] == "LIVE" and len(all_of(events, "meta")) == 1


# ---- daily ceiling ----------------------------------------------------------------------------


async def test_usage_is_recorded_after_every_model_call_and_exhaustion_switches_modes(tmp_path):
    settings = make_settings(tmp_path, llm_daily_token_budget=1000)
    model = ScriptedModel([tool_round(RESOLVE, usage=(500, 20)), answer(GOOD_ANSWER, usage=(600, 40)), answer("never used")])
    app, _, database = build_app(tmp_path, model=model, settings=settings)

    _, events = await run_turn(app, CUSTOM)
    assert first(events, "meta")["mode"] == "LIVE" and first(events, "done")["usage"] == {"input_tokens": 1100, "output_tokens": 60}
    row = database.query_one("SELECT input_tokens, output_tokens, turns FROM llm_usage")
    assert (row["input_tokens"], row["output_tokens"], row["turns"]) == (1100, 60, 1)

    _, events = await run_turn(app, HERO.prompt, prompt_id=HERO.id)
    assert_replay_of(events, HERO, "DAILY_BUDGET_EXHAUSTED")
    _, events = await run_turn(app, CUSTOM)
    assert first(events, "meta")["replay"] is None
    assert first(events, "status")["code"] == "DAILY_BUDGET_EXHAUSTED" and "daily LLM budget" in answer_text(events)
    assert len(model.requests) == 2  # no model call after the ceiling

    async with client_for(app) as client:
        assert (await client.get("/api/config")).json()["llm"]["reason"] == "DAILY_BUDGET_EXHAUSTED"
        health = (await client.get("/health")).json()
    assert health["llm"] == {"configured": True, "available": False, "reason": "DAILY_BUDGET_EXHAUSTED"}


async def test_tokens_of_a_turn_that_fails_later_are_still_counted(tmp_path):
    model = ScriptedModel([tool_round(RESOLVE, usage=(700, 30)), LLMUnavailableError("timeout")])
    app, _, database = build_app(tmp_path, model=model)
    await run_turn(app, CUSTOM)
    row = database.query_one("SELECT input_tokens, output_tokens FROM llm_usage")
    assert (row["input_tokens"], row["output_tokens"]) == (700, 30)


def test_usd_cap_applies_only_when_prices_are_set(tmp_path):
    database = RuntimeDB(tmp_path / "runtime.db")
    free = make_settings(tmp_path, llm_daily_token_budget=10_000_000, llm_daily_usd_cap=1.0)
    ledger = UsageLedger(database, free)
    ledger.record(Usage(900_000, 100_000))
    assert ledger.spent_usd() == 0.0 and not ledger.exhausted()  # prices 0: the token budget alone decides

    priced = replace(free, llm_usd_per_mtok_input=1.0, llm_usd_per_mtok_output=2.0)
    priced_ledger = UsageLedger(database, priced)
    assert priced_ledger.spent_usd() == pytest.approx(1.1) and priced_ledger.exhausted()
    assert not UsageLedger(database, replace(priced, llm_daily_usd_cap=2.0)).exhausted()
    assert UsageLedger(database, replace(free, llm_daily_token_budget=1_000_000)).exhausted()


def test_ledger_counts_in_memory_without_a_database(tmp_path):
    ledger = UsageLedger(None, make_settings(tmp_path, llm_daily_token_budget=100))
    ledger.record(Usage(60, 30))
    assert not ledger.exhausted()
    ledger.record(Usage(10, 0))
    ledger.count_turn()
    today = ledger.today()
    assert (today.total_tokens, today.turns) == (100, 1) and ledger.exhausted()


# ---- concurrency cap --------------------------------------------------------------------------


async def test_live_turns_are_capped_and_a_waiting_turn_gets_a_busy_notice(tmp_path):
    gateway = FakeGateway(delay_s=0.4)
    model = ScriptedModel([tool_round(RESOLVE), answer("Nothing to report."), answer("never used")])
    app, _, _ = build_app(tmp_path, gateway=gateway, model=model, max_live_turns=1, slot_wait_s=0.05)
    results: dict[str, list] = {}

    async def turn(name: str, delay: float) -> None:
        await anyio.sleep(delay)
        results[name] = (await run_turn(app, CUSTOM))[1]

    async with anyio.create_task_group() as group:
        group.start_soon(turn, "first", 0.0)
        group.start_soon(turn, "second", 0.1)

    assert answer_text(results["first"]) == "Nothing to report."
    second = results["second"]
    assert [status["code"] for status in all_of(second, "status")] == ["QUEUED", "BUSY"]
    assert "maximum number of live turns" in answer_text(second) and "error" not in types_of(second)
    assert types_of(second)[-1] == "done" and len(model.requests) == 2
    assert app.state.services.turns.live_slots_free == 1  # both turns gave their slot back


async def test_a_queued_turn_starts_when_a_slot_frees(tmp_path):
    gateway = FakeGateway(delay_s=0.1)
    steps = [tool_round(RESOLVE), answer("Nothing to report."), answer("Nothing to report.")]
    model = ScriptedModel(steps)
    app, _, _ = build_app(tmp_path, gateway=gateway, model=model, max_live_turns=1, slot_wait_s=5.0)
    results: list[list] = []

    async def turn(delay: float) -> None:
        await anyio.sleep(delay)
        results.append((await run_turn(app, CUSTOM))[1])

    async with anyio.create_task_group() as group:
        group.start_soon(turn, 0.0)
        group.start_soon(turn, 0.03)

    assert [answer_text(events) for events in results] == ["Nothing to report."] * 2
    assert "QUEUED" in [status["code"] for status in all_of(results[1], "status")]


async def test_ten_sessions_run_live_at_the_same_time_with_the_default_limits(tmp_path):
    """REQ-PF-005: 10 concurrent sessions, none refused and none queued behind another."""
    gateway = FakeGateway(delay_s=0.2)
    sessions = 10
    release = anyio.Event()
    waiting = 0

    async def first_round(_messages) -> object:
        nonlocal waiting
        waiting += 1
        if waiting == sessions:
            release.set()
        with anyio.fail_after(5):  # every session must reach the model before any of them goes on
            await release.wait()
        return tool_round(RESOLVE)

    class ConcurrentModel(ScriptedModel):
        async def complete(self, messages, *, tools=(), allow_tool_calls=True, max_tokens):
            self.requests.append({"messages": list(messages)})
            if not any(message.role == "tool" for message in messages):
                return await first_round(messages)
            return answer(GOOD_ANSWER)

    model = ConcurrentModel([])
    app, _, _ = build_app(tmp_path, gateway=gateway, model=model)  # default max_live_turns
    results: list[list] = []

    async def turn() -> None:
        results.append((await run_turn(app, CUSTOM))[1])

    async with anyio.create_task_group() as group:
        for _ in range(sessions):
            group.start_soon(turn)

    assert len(results) == sessions
    for events in results:
        assert [meta["mode"] for meta in all_of(events, "meta")] == ["LIVE"]
        assert answer_text(events) == GOOD_ANSWER and types_of(events)[-1] == "done"
        codes = [status["code"] for status in all_of(events, "status")]
        assert "QUEUED" not in codes and "BUSY" not in codes and "error" not in types_of(events)
    assert app.state.services.turns.live_slots_free == sessions


# ---- replay store ---------------------------------------------------------------------------


def test_seeds_are_loaded_when_missing_or_older(tmp_path):
    database = RuntimeDB(tmp_path / "runtime.db")
    store = ReplayStore(database, SEED_DIR)
    assert store.load_seeds() == len(HERO_PROMPTS)
    assert store.available_ids() == {hero.id for hero in HERO_PROMPTS}
    assert ReplayStore(database, SEED_DIR).load_seeds() == 0  # already current

    old = replace(Transcript.from_document(seed_document(HERO.id)), captured_at_utc="2020-01-01T00:00:00Z")
    store.put(old)
    assert store.load_seeds() == 1 and store.get(HERO).captured_at_utc == seed_document(HERO.id)["captured_at_utc"]

    newer = replace(old, captured_at_utc="2099-01-01T00:00:00Z", synthesis="llm", model="some-model")
    store.put(newer)
    assert store.load_seeds() == 0 and store.get(HERO).synthesis == "llm"  # a newer capture is kept


def test_a_seed_with_the_same_capture_time_and_a_new_answer_replaces_the_stored_one(tmp_path):
    """A deployment that seeded its runtime.db before an upgrade must serve the shipped answer, not the old one."""
    database = RuntimeDB(tmp_path / "runtime.db")
    shipped = Transcript.from_document(seed_document(HERO.id))
    old_events = tuple(
        {"type": "answer_token", "data": {"text": "The answer of the previous release."}} if event["type"] == "answer_token" else event
        for event in shipped.events
    )
    ReplayStore(database, SEED_DIR).put(replace(shipped, events=old_events))  # same captured_at_utc, older answer

    store = ReplayStore(database, SEED_DIR)
    assert store.load_seeds() == len(HERO_PROMPTS)
    assert store.get(HERO) == shipped
    assert ReplayStore(database, SEED_DIR).load_seeds() == 0  # nothing to do the next time


def test_a_transcript_for_a_different_prompt_text_is_not_served(tmp_path):
    store = ReplayStore(RuntimeDB(tmp_path / "runtime.db"), tmp_path)
    store.put(replace(Transcript.from_document(seed_document(HERO.id)), prompt="An older wording of the prompt."))
    assert store.get(HERO) is None and store.available_ids() == set()


def test_unreadable_seed_files_are_skipped(tmp_path):
    (tmp_path / "broken.json").write_text("{not json", encoding="utf-8")
    (tmp_path / "wrong.json").write_text('{"prompt_id": "x"}', encoding="utf-8")
    store = ReplayStore(None, tmp_path)
    assert store.load_seeds() == 0 and store.available_ids() == set()


def test_store_serves_seeds_from_memory_without_a_database():
    store = ReplayStore(None, SEED_DIR)
    assert store.load_seeds() == len(HERO_PROMPTS) and store.get(HERO) is not None


def test_build_transcript_drops_turn_envelope_events_and_merges_the_answer():
    recorded = [
        ("meta", {"seq": 0, "t_ms": 0.1, "mode": "LIVE"}),
        ("tool_start", {"seq": 1, "t_ms": 1.0, "call_id": "c1", "tool": "resolve_rr_footnote"}),
        ("answer_token", {"seq": 2, "t_ms": 2.0, "text": "Hello "}),
        ("answer_token", {"seq": 3, "t_ms": 2.1, "text": "world."}),
        ("citations", {"seq": 4, "t_ms": 3.0, "validated": True, "anchors": [], "unanchored": [], "removed": []}),
        ("done", {"seq": 5, "t_ms": 3.1}),
    ]
    transcript = build_transcript(HERO, recorded, synthesis="scripted", model=None, captured_at_utc="2026-12-29T00:00:00Z")
    assert [event["type"] for event in transcript.events] == ["tool_start", "answer_token", "citations"]
    assert transcript.events[1]["data"] == {"text": "Hello world."}
    assert all("seq" not in event["data"] and "t_ms" not in event["data"] for event in transcript.events)
    assert Transcript.from_document(json.loads(transcript.to_json())) == transcript


# ---- privacy ----------------------------------------------------------------------------------


async def test_no_prompt_text_and_no_client_address_reach_runtime_db(tmp_path):
    model = ScriptedModel([tool_round(RESOLVE), answer(GOOD_ANSWER)])
    app, _, database = build_app(tmp_path, model=model)
    secret_prompt = "A private question about zanzibar-7731 spectrum plans"
    await run_turn(app, secret_prompt, headers={"X-Forwarded-For": "203.0.113.77"})
    database.close()

    connection = sqlite3.connect(tmp_path / "runtime.db")
    tables = [row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")]
    dump = "\n".join(str(row) for table in tables if table != "demo_replays" for row in connection.execute(f"SELECT * FROM {table}"))  # noqa: S608
    replay_prompts = [row[0] for row in connection.execute("SELECT prompt_text FROM demo_replays")]
    connection.close()
    assert "zanzibar-7731" not in dump and "203.0.113.77" not in dump and GOOD_ANSWER not in dump
    assert sorted(replay_prompts) == sorted(hero.prompt for hero in HERO_PROMPTS)  # only the shipped prompts
    raw = (tmp_path / "runtime.db").read_bytes()
    assert b"zanzibar-7731" not in raw and b"203.0.113.77" not in raw


# ---- the ceiling inside a turn, the turn timeout, the unpriced USD cap --------------------------------


async def test_the_budget_is_checked_before_every_model_call_of_a_turn(tmp_path):
    """A turn that reaches the daily ceiling makes no further model call and says what happened."""
    settings = make_settings(tmp_path, llm_daily_token_budget=1000)
    model = ScriptedModel([tool_round(RESOLVE, usage=(990, 20)), answer("never asked for")])
    app, _, database = build_app(tmp_path, model=model, settings=settings)

    _, events = await run_turn(app, CUSTOM)
    assert len(model.requests) == 1  # the second call would have been past the ceiling
    assert [meta["mode"] for meta in all_of(events, "meta")] == ["LIVE", "CACHED_REPLAY"]
    warnings = [status for status in all_of(events, "status") if status["level"] != "info"]
    assert [(status["source"], status["code"]) for status in warnings] == [("LLM", "DAILY_BUDGET_EXHAUSTED")]
    assert "during this turn" in warnings[0]["message"]
    assert "no answer could be written for this turn" in answer_text(events) and "daily LLM budget" in answer_text(events)
    assert types_of(events)[-1] == "done" and "error" not in types_of(events)
    assert database.query_one("SELECT input_tokens FROM llm_usage")["input_tokens"] == 990
    assert app.state.services.turns.live_slots_free == MAX_LIVE_TURNS


async def test_a_preloaded_prompt_that_reaches_the_ceiling_mid_turn_falls_back_to_its_replay(tmp_path):
    settings = make_settings(tmp_path, llm_daily_token_budget=1000)
    model = ScriptedModel([tool_round(RESOLVE, usage=(990, 20)), answer("never asked for")])
    app, _, _ = build_app(tmp_path, model=model, settings=settings)
    _, events = await run_turn(app, HERO.prompt, prompt_id=HERO.id)
    assert len(model.requests) == 1
    second = all_of(events, "meta")[1]
    assert second["mode"] == "CACHED_REPLAY" and second["replay"]["reason"] == "DAILY_BUDGET_EXHAUSTED"
    assert first(events, "citations")["validated"] is True and types_of(events)[-1] == "done"


async def test_no_repair_call_is_made_past_the_ceiling_and_the_draft_is_stripped_instead(tmp_path):
    settings = make_settings(tmp_path, llm_daily_token_budget=1000)
    draft = f"{GOOD_ANSWER} Kenya reached 97 % coverage in 2024."
    model = ScriptedModel([tool_round(RESOLVE, usage=(400, 20)), answer(draft, usage=(600, 40)), answer("never asked for")])
    app, _, _ = build_app(tmp_path, model=model, settings=settings)
    _, events = await run_turn(app, CUSTOM)
    assert len(model.requests) == 2  # no third call for the repair
    citations = first(events, "citations")
    assert citations["validated"] is False and citations["removed"] == ["Kenya reached 97 % coverage in 2024."]
    assert "97 %" not in answer_text(events) and "[[RR 5.430A]]" in answer_text(events)
    assert first(events, "meta")["mode"] == "LIVE" and len(all_of(events, "meta")) == 1


async def test_sending_the_answer_is_inside_the_turn_timeout_and_the_slot_is_free_before_the_error(tmp_path):
    """A client that stops reading must not hold a LIVE slot for longer than the turn timeout."""
    model = ScriptedModel([answer("Nothing to report. " * 40)])
    app, _, _ = build_app(tmp_path, model=model, max_live_turns=1)
    turns = app.state.services.turns
    turns._turn_timeout_s = 0.3
    seen: list[tuple[str, int]] = []
    stalled = False

    async def sink(event_type: str, data: dict) -> None:
        nonlocal stalled
        seen.append((event_type, turns.live_slots_free))
        if event_type == "answer_token" and not stalled:
            stalled = True
            await anyio.sleep(30)  # the client does not read; cancelled by the turn timeout

    with anyio.fail_after(5):
        await turns.run(ChatTurn(CUSTOM, None, "session-0001"), sink)
    kinds = [kind for kind, _ in seen]
    assert kinds[-2:] == ["error", "done"] and "citations" not in kinds
    assert dict(seen)["error"] == 1 and turns.live_slots_free == 1  # released before the error was written


async def test_the_live_slot_is_released_before_the_replay_fallback_is_streamed(tmp_path):
    model = ScriptedModel([tool_round(RESOLVE), LLMUnavailableError("timeout")])
    app, _, _ = build_app(tmp_path, model=model, max_live_turns=1)
    turns = app.state.services.turns
    free_at: dict[str, int] = {}

    async def sink(event_type: str, data: dict) -> None:
        free_at.setdefault(f"{event_type}:{data.get('mode', '')}", turns.live_slots_free)

    await turns.run(ChatTurn(HERO.prompt, HERO.id, "session-0001"), sink)
    assert free_at["meta:LIVE"] == 1 and free_at["tool_start:"] == 0  # the live attempt held the slot
    assert free_at["meta:CACHED_REPLAY"] == 1 and free_at["done:CACHED_REPLAY"] == 1


def test_a_usd_cap_without_prices_is_reported_once_at_startup(tmp_path, caplog):
    unpriced = make_settings(tmp_path, llm_daily_usd_cap=5.0)
    priced = make_settings(tmp_path, llm_daily_usd_cap=5.0, llm_usd_per_mtok_input=3.0)
    with caplog.at_level("WARNING", logger="one_itu.web"):
        build_app(tmp_path, model=ScriptedModel([]), settings=unpriced)
        assert [record.getMessage() for record in caplog.records if "LLM_DAILY_USD_CAP" in record.getMessage()] == [
            "LLM_DAILY_USD_CAP is set, but LLM_USD_PER_MTOK_INPUT and LLM_USD_PER_MTOK_OUTPUT are 0, so the USD cap "
            f"is not enforced. The daily ceiling is LLM_DAILY_TOKEN_BUDGET={unpriced.llm_daily_token_budget} tokens."
        ]
        caplog.clear()
        build_app(tmp_path, model=ScriptedModel([]), settings=priced)   # prices known: the cap works
        build_app(tmp_path, model=None, settings=unpriced)              # no model: nothing to spend
        assert not [record for record in caplog.records if "LLM_DAILY_USD_CAP" in record.getMessage()]
