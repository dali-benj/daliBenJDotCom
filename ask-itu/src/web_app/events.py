"""The event vocabulary of one chat turn and its Server-Sent Events wire format (REQ-FN-402).

A turn is a sequence of typed events. `TurnEvents` stamps each one with `seq` (from 0) and `t_ms`
(milliseconds since the turn started) and hands it to a sink: the HTTP stream in the web app, a list
in the replay capture tool. Live turns, scripted turns and cached replays all go through it, so the
browser sees one format whatever produced the turn.
"""

from __future__ import annotations

import json
import time
from collections.abc import Awaitable, Callable
from typing import Any, Literal

import anyio

EventType = Literal[
    "meta", "status", "tool_start", "tool_result", "graph_update", "answer_token", "citations", "error", "done"
]
StatusLevel = Literal["info", "warning", "error"]
StatusSource = Literal["LLM", "ITU_DATAHUB_V2", "WB_DATA360_ITU_DH", "IETF_DATATRACKER_V1", "MCP", "GATEWAY"]

EventSink = Callable[[str, dict[str, Any]], Awaitable[None]]

SSE_PING = b": ping\n\n"

# Answer text is sent in chunks of about this many characters, cut at a space where possible.
ANSWER_CHUNK_CHARS = 48


def encode_sse(event_type: str, data: dict[str, Any]) -> bytes:
    """`event: <type>\\ndata: <one-line JSON>\\n\\n`. json.dumps never emits a raw newline."""
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    return f"event: {event_type}\ndata: {payload}\n\n".encode()


def chunk_answer(text: str, size: int = ANSWER_CHUNK_CHARS) -> list[str]:
    """Split an answer into small chunks whose concatenation is exactly `text`."""
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            cut = text.rfind(" ", start + size // 2, end + 1)
            if cut > start:
                end = cut + 1
        chunks.append(text[start:end])
        start = end
    return chunks


class TurnEvents:
    """Stamps and forwards the events of one turn. Not shared between turns."""

    def __init__(self, sink: EventSink) -> None:
        self._sink = sink
        self._started = time.perf_counter()
        self._seq = 0
        self.answer_started = False

    def elapsed_ms(self) -> float:
        return round((time.perf_counter() - self._started) * 1000, 1)

    async def emit(self, event_type: EventType, data: dict[str, Any]) -> None:
        stamped = {"seq": self._seq, "t_ms": self.elapsed_ms(), **data}
        self._seq += 1
        if event_type == "answer_token":
            self.answer_started = True
        await self._sink(event_type, stamped)

    async def status(self, level: StatusLevel, source: StatusSource, code: str, message: str) -> None:
        await self.emit("status", {"level": level, "source": source, "code": code, "message": message})

    async def answer(self, text: str, *, delay_s: float = 0.0) -> None:
        """Send a complete, already validated answer as `answer_token` chunks."""
        for chunk in chunk_answer(text):
            await self.emit("answer_token", {"text": chunk})
            if delay_s:
                await anyio.sleep(delay_s)
