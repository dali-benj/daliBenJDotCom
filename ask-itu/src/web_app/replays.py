"""Cached replays of the preloaded prompts (REQ-FN-404, SAD ADR-007, VC-04.2, CR-06).

A transcript is the recorded event sequence of one hero turn: real tool calls, real envelopes, the
validated answer. Seed transcripts ship as JSON files next to this module and are copied into
`runtime.db.demo_replays` at startup when the row is missing or older than the file, so a fresh
`docker compose up` with no LLM key can still show every preloaded prompt.

A replay is streamed with the same event types as a live turn, re-timed to a few seconds. Its
`meta` event says CACHED_REPLAY, when the transcript was captured, what composed the answer
("llm" or "scripted") and why a replay is shown. Nothing in it is presented as live.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import anyio

from one_itu_common.db import RuntimeDB

from .events import TurnEvents, chunk_answer
from .hero_prompts import HERO_PROMPTS, HeroPrompt

logger = logging.getLogger("one_itu.web.replays")

SEED_DIR = Path(__file__).resolve().parent / "replays"
Synthesis = Literal["llm", "scripted"]

# Events regenerated for every replay rather than stored.
_NOT_STORED = frozenset({"meta", "done", "error"})


@dataclass(frozen=True)
class Transcript:
    prompt_id: str
    prompt: str
    captured_at_utc: str
    synthesis: Synthesis
    model: str | None
    events: tuple[dict[str, Any], ...]  # {"type": ..., "data": {...}} without seq and t_ms

    def to_json(self) -> str:
        document = {
            "prompt_id": self.prompt_id,
            "prompt": self.prompt,
            "captured_at_utc": self.captured_at_utc,
            "synthesis": self.synthesis,
            "model": self.model,
            "events": list(self.events),
        }
        return json.dumps(document, ensure_ascii=False, indent=1) + "\n"

    @classmethod
    def from_document(cls, document: dict[str, Any]) -> Transcript:
        events = tuple(
            {"type": event["type"], "data": event["data"]}
            for event in document["events"]
            if event["type"] not in _NOT_STORED
        )
        synthesis = document["synthesis"]
        if synthesis not in ("llm", "scripted"):
            raise ValueError(f"unknown synthesis {synthesis!r}")
        return cls(
            prompt_id=str(document["prompt_id"]),
            prompt=str(document["prompt"]),
            captured_at_utc=str(document["captured_at_utc"]),
            synthesis=synthesis,
            model=document.get("model"),
            events=events,
        )

    @property
    def tool_calls(self) -> int:
        return sum(1 for event in self.events if event["type"] == "tool_start")


def build_transcript(
    hero: HeroPrompt, recorded: list[tuple[str, dict[str, Any]]], *, captured_at_utc: str, synthesis: Synthesis, model: str | None
) -> Transcript:
    """Turn the stamped events of a captured turn into a transcript: one answer event, no timing fields."""
    events: list[dict[str, Any]] = []
    answer_event: dict[str, Any] | None = None
    for event_type, data in recorded:
        if event_type in _NOT_STORED:
            continue
        body = {key: value for key, value in data.items() if key not in ("seq", "t_ms")}
        if event_type != "answer_token":
            events.append({"type": event_type, "data": body})
        elif answer_event is None:
            answer_event = {"type": "answer_token", "data": {"text": body["text"]}}
            events.append(answer_event)
        else:
            answer_event["data"]["text"] += body["text"]
    return Transcript(hero.id, hero.prompt, captured_at_utc, synthesis, model, tuple(events))


class ReplayStore:
    """Reads and seeds `demo_replays`. Without a writable runtime.db it serves the seed files from memory."""

    def __init__(self, db: RuntimeDB | None, seed_dir: Path = SEED_DIR) -> None:
        self._db = db
        self._seed_dir = seed_dir
        self._memory: dict[str, Transcript] = {}

    def load_seeds(self) -> int:
        """Copy seed transcripts into the store when missing, older than the file, or captured at the same
        time with another content (a shipped seed whose answer was regenerated from the same tool calls).
        A stored transcript that is newer than the file is kept. Returns how many were written."""
        written = 0
        for path in sorted(self._seed_dir.glob("*.json")):
            try:
                transcript = Transcript.from_document(json.loads(path.read_text(encoding="utf-8")))
            except (OSError, ValueError, KeyError, TypeError):
                logger.warning("replay seed %s is unreadable and was skipped", path.name)
                continue
            current = self._read(transcript.prompt_id)
            stale = current is not None and (
                current.captured_at_utc < transcript.captured_at_utc
                or (current.captured_at_utc == transcript.captured_at_utc and current != transcript)
            )
            if current is None or stale:
                self.put(transcript)
                written += 1
        return written

    def put(self, transcript: Transcript) -> None:
        self._memory[transcript.prompt_id] = transcript
        if self._db is not None:
            self._db.execute(
                "INSERT INTO demo_replays (prompt_id, prompt_text, events_json, captured_at_utc) VALUES (?, ?, ?, ?) "
                "ON CONFLICT (prompt_id) DO UPDATE SET prompt_text = excluded.prompt_text, "
                "events_json = excluded.events_json, captured_at_utc = excluded.captured_at_utc",
                (transcript.prompt_id, transcript.prompt, transcript.to_json(), transcript.captured_at_utc),
            )

    def _read(self, prompt_id: str) -> Transcript | None:
        if self._db is None:
            return self._memory.get(prompt_id)
        row = self._db.query_one("SELECT events_json FROM demo_replays WHERE prompt_id = ?", (prompt_id,))
        if row is None:
            return None
        try:
            return Transcript.from_document(json.loads(row["events_json"]))
        except (ValueError, KeyError, TypeError):
            logger.warning("stored replay %s is unreadable", prompt_id)
            return None

    def get(self, hero: HeroPrompt) -> Transcript | None:
        """The transcript of a preloaded prompt, unless it was captured for a different prompt text."""
        transcript = self._read(hero.id)
        if transcript is None or transcript.prompt != hero.prompt or not transcript.events:
            return None
        return transcript

    def available_ids(self) -> set[str]:
        return {hero.id for hero in HERO_PROMPTS if self.get(hero) is not None}


@dataclass(frozen=True)
class ReplayPace:
    """Pauses, in seconds, that make a replay read like a turn instead of a dump. `ReplayPace.instant()` for tests."""

    tool_start: float = 0.12
    tool_result_min: float = 0.15
    tool_result_max: float = 0.6
    other: float = 0.05
    answer_chunk: float = 0.012

    @classmethod
    def instant(cls) -> ReplayPace:
        return cls(0.0, 0.0, 0.0, 0.0, 0.0)

    def before(self, event: dict[str, Any]) -> float:
        if event["type"] == "tool_start":
            return self.tool_start
        if event["type"] == "tool_result":
            recorded_s = float(event["data"].get("latency_ms") or 0) / 1000
            return min(self.tool_result_max, max(self.tool_result_min, recorded_s))
        return self.other


async def stream_replay(
    transcript: Transcript, events: TurnEvents, pace: ReplayPace, *, call_id_prefix: str = ""
) -> None:
    """Emit the stored events of a transcript. `call_id_prefix` keeps ids apart from calls already shown in this turn."""
    for event in transcript.events:
        data = dict(event["data"])
        if call_id_prefix and "call_id" in data:
            data["call_id"] = call_id_prefix + data["call_id"]
        if call_id_prefix and event["type"] == "citations":
            data["anchors"] = [{**item, "call_id": call_id_prefix + item["call_id"]} for item in data.get("anchors") or []]
        pause = pace.before(event)
        if pause:
            await anyio.sleep(pause)
        if event["type"] == "answer_token":
            for chunk in chunk_answer(data["text"]):
                await events.emit("answer_token", {"text": chunk})
                if pace.answer_chunk:
                    await anyio.sleep(pace.answer_chunk)
            continue
        await events.emit(event["type"], data)
