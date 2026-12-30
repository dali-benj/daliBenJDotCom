"""Capture the cached-replay transcripts of the preloaded prompts (REQ-FN-404, SAD ADR-007).

    uv run python -m web_app.capture_replays [--synthesis scripted|llm] [--prompt-id ID ...] [--out DIR]

Runs each preloaded prompt against the live MCP server at MCP_URL and writes one transcript per
prompt to `src/web_app/replays/<prompt_id>.json`. The web app loads those files into runtime.db at
startup.

* `scripted` (default) needs no model: the prompt's fixed plan of tool calls is executed over MCP
  and the answer is composed from the results by templates.
* `llm` runs the real orchestrator with the configured model (LLM_BASE_URL, LLM_MODEL, LLM_API_KEY).

A transcript is written only when its answer passes the citation validator unchanged.
"""

from __future__ import annotations

import argparse
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import anyio

from one_itu_common.config import Settings, get_settings

from .budget import LlmGate, UsageLedger
from .events import TurnEvents
from .hero_prompts import HERO_PROMPTS, HeroPrompt
from .llm_adapter import build_chat_model
from .mcp_gateway import McpGateway, McpUnavailable, ToolGateway
from .replays import SEED_DIR, ReplayStore, Synthesis, Transcript, build_transcript
from .scripted import run_scripted_plan
from .tool_session import ToolSession
from .turns import ChatTurn, TurnService

_SESSION = "capture-replays"
Recorded = list[tuple[str, dict[str, Any]]]


class CaptureError(Exception):
    """The turn did not produce a transcript worth shipping."""


def _utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


async def capture_scripted(hero: HeroPrompt, gateway: ToolGateway) -> Transcript:
    recorded: Recorded = []

    async def sink(event_type: str, data: dict[str, Any]) -> None:
        recorded.append((event_type, data))

    events = TurnEvents(sink)
    report = await run_scripted_plan(hero, ToolSession(gateway, events, _SESSION))
    if not report.ok:
        problems = "; ".join(f"{problem.kind}: {problem.text}" for problem in report.problems)
        raise CaptureError(f"the scripted answer failed the citation validator ({problems})")
    await events.answer(report.answer)
    await events.emit("citations", report.as_event())
    return build_transcript(hero, recorded, captured_at_utc=_utc_now(), synthesis="scripted", model=None)


async def capture_llm(hero: HeroPrompt, gateway: ToolGateway, settings: Settings) -> Transcript:
    model = build_chat_model(settings)
    if model is None:
        raise CaptureError("no LLM is configured (LLM_BASE_URL, LLM_MODEL, LLM_API_KEY)")
    recorded: Recorded = []

    async def sink(event_type: str, data: dict[str, Any]) -> None:
        recorded.append((event_type, data))

    ledger = UsageLedger(None, settings)
    turns = TurnService(
        settings=settings, gateway=gateway, model=model, ledger=ledger,
        gate=LlmGate(configured=True, ledger=ledger), replays=ReplayStore(None, Path("/nonexistent")),
        answer_chunk_delay_s=0.0,
    )
    try:
        await turns.run(ChatTurn(hero.prompt, hero.id, _SESSION), sink)
    finally:
        await model.aclose()
    by_type = {event_type: data for event_type, data in recorded}
    if "error" in by_type or any(data["mode"] != "LIVE" for event_type, data in recorded if event_type == "meta"):
        raise CaptureError("the LIVE turn did not complete")
    if not by_type.get("citations", {}).get("validated"):
        raise CaptureError("the model's answer did not pass the citation validator unchanged")
    return build_transcript(hero, recorded, captured_at_utc=_utc_now(), synthesis="llm", model=model.model)


async def capture(synthesis: Synthesis, prompt_ids: list[str], out_dir: Path, settings: Settings) -> int:
    """Capture the selected prompts. Returns the number of failures."""
    heroes = [hero for hero in HERO_PROMPTS if not prompt_ids or hero.id in prompt_ids]
    gateway = McpGateway(settings.mcp_url, ready_timeout_s=10.0)
    failures = 0
    async with anyio.create_task_group() as group:
        await group.start(gateway.run)
        for hero in heroes:
            try:
                if synthesis == "scripted":
                    transcript = await capture_scripted(hero, gateway)
                else:
                    transcript = await capture_llm(hero, gateway, settings)
            except (CaptureError, McpUnavailable) as exc:
                failures += 1
                print(f"FAILED  {hero.id}: {exc}", file=sys.stderr)
                continue
            if any(event["data"].get("is_error") for event in transcript.events if event["type"] == "tool_result"):
                failures += 1
                print(f"FAILED  {hero.id}: a tool call returned an error; the transcript was not written", file=sys.stderr)
                continue
            path = out_dir / f"{hero.id}.json"
            path.write_text(transcript.to_json(), encoding="utf-8")
            print(f"written {path} ({path.stat().st_size} bytes, {transcript.tool_calls} tool calls, {synthesis})")
        gateway.close()
        group.cancel_scope.cancel()
    return failures


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m web_app.capture_replays", description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--synthesis", choices=("scripted", "llm"), default="scripted")
    parser.add_argument("--prompt-id", action="append", default=[], choices=[hero.id for hero in HERO_PROMPTS])
    parser.add_argument("--out", type=Path, default=SEED_DIR, help="folder for the transcript files")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    failures = anyio.run(capture, args.synthesis, args.prompt_id, args.out, get_settings())
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
