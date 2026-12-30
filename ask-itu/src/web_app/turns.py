"""One chat turn from request to `done`: mode decision, LIVE run, cached replay, polite notice.

Modes (REQ-FN-404, SAD ADR-007, VC-04.2):

* LIVE: the model is configured, the daily budget has room and the provider answers.
* CACHED_REPLAY with a transcript: a preloaded prompt when the model is not configured, the budget
  is used up, the provider fails before any answer text was sent, or the client asked for a replay.
* CACHED_REPLAY without a transcript (`replay: null`): a custom prompt in those situations. The
  turn carries a status notice and a short explanation; it is not an error.

A LIVE turn that loses the provider sends a second `meta` event with the new mode, so the mode a
browser shows is always the mode of the answer it shows.

Privacy (SAD VC-06.1): the prompt and the answer live only in this coroutine. Nothing here writes
them to disk or to a log; log records carry the turn id, the mode and counters.
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass
from typing import Any, Literal

import anyio

from one_itu_common.config import Settings

from .budget import BudgetExhausted, LlmGate, UsageLedger
from .citations import CitationReport
from .events import EventSink, TurnEvents
from .hero_prompts import HeroPrompt, find_hero_prompt
from .llm_adapter import ChatModel, LLMAuthError, LLMError, LLMRateLimitError, LLMUnavailableError, Usage
from .mcp_gateway import McpUnavailable, ToolGateway
from .orchestrator import Orchestrator
from .replays import ReplayPace, ReplayStore, Transcript, stream_replay
from .tool_session import ToolSession

logger = logging.getLogger("one_itu.web.turns")

Mode = Literal["LIVE", "CACHED_REPLAY"]
ReplayReason = Literal["NO_API_KEY", "DAILY_BUDGET_EXHAUSTED", "PROVIDER_UNREACHABLE", "REQUESTED"]

# REQ-PF-005 asks for 10 concurrent sessions without a dropped request, so 10 turns may run LIVE at
# once. The bill is bounded by the daily ceiling and the per-address rate limit, not by this number.
MAX_LIVE_TURNS = 10
SLOT_WAIT_S = 8.0
TURN_TIMEOUT_S = 150.0
ANSWER_CHUNK_DELAY_S = 0.008

_REASON_TEXT: dict[str, str] = {
    "NO_API_KEY": "no LLM provider is configured on this deployment",
    "DAILY_BUDGET_EXHAUSTED": "the daily LLM budget of this public demo is used up",
    "PROVIDER_UNREACHABLE": "the LLM provider did not answer",
    "REQUESTED": "a cached replay was requested",
}
_LLM_FAILURE_TEXT: dict[str, str] = {
    "LLM_AUTH_FAILED": "The LLM provider rejected the gateway's credentials.",
    "LLM_RATE_LIMITED": "The LLM provider reported a rate or quota limit.",
    "LLM_UNREACHABLE": "The LLM provider did not answer.",
    "LLM_REQUEST_REJECTED": "The LLM provider rejected the request.",
    "LLM_MALFORMED_RESPONSE": "The LLM provider sent a response that could not be read.",
    "LLM_REFUSED": "The language model declined to answer this question.",
}


@dataclass(frozen=True)
class ChatTurn:
    prompt: str
    prompt_id: str | None
    session_id: str
    force_replay: bool = False


class TurnService:
    """Runs turns. One instance per app; holds the shared limits (LIVE slots, budget, provider state)."""

    def __init__(
        self,
        *,
        settings: Settings,
        gateway: ToolGateway,
        model: ChatModel | None,
        ledger: UsageLedger,
        gate: LlmGate,
        replays: ReplayStore,
        pace: ReplayPace | None = None,
        max_live_turns: int = MAX_LIVE_TURNS,
        slot_wait_s: float = SLOT_WAIT_S,
        turn_timeout_s: float = TURN_TIMEOUT_S,
        answer_chunk_delay_s: float = ANSWER_CHUNK_DELAY_S,
    ) -> None:
        self._settings = settings
        self._gateway = gateway
        self._model = model
        self._ledger = ledger
        self._gate = gate
        self._replays = replays
        self._pace = pace or ReplayPace()
        self._live_slots = anyio.Semaphore(max_live_turns)
        self._slot_wait_s = slot_wait_s
        self._turn_timeout_s = turn_timeout_s
        self._answer_chunk_delay_s = answer_chunk_delay_s

    @property
    def live_slots_free(self) -> int:
        return int(self._live_slots.value)

    async def run(self, turn: ChatTurn, sink: EventSink) -> None:
        """Stream one turn into `sink`. Always ends with `done`, unless the caller cancels it."""
        events = TurnEvents(sink)
        turn_id = uuid.uuid4().hex[:16]
        hero = find_hero_prompt(turn.prompt_id, turn.prompt)
        state = _TurnState(turn_id=turn_id, turn=turn, hero=hero, events=events)
        reason: ReplayReason | None = "REQUESTED" if turn.force_replay else self._gate.unavailable_reason()
        try:
            if reason is None and self._model is not None:
                await self._live(state, self._model)
            else:
                await self._without_model(state, reason or "NO_API_KEY")
        except Exception:
            # Never the prompt, never the exception text of a provider: the traceback goes to the server log only.
            logger.exception("turn %s failed unexpectedly", turn_id)
            await events.emit("error", {"code": "INTERNAL_ERROR", "message": "The turn failed unexpectedly. The failure was logged."})
            await self._done(state)
        logger.info("turn %s finished: mode=%s tool_calls=%d ms=%.0f", turn_id, state.mode, state.tool_calls, events.elapsed_ms())

    # ---- LIVE ----------------------------------------------------------------------------

    async def _live(self, state: _TurnState, model: ChatModel) -> None:
        await self._meta(state, "LIVE", model.model, None)
        if not await self._acquire_slot(state):
            return
        # The LIVE slot is held for the model work and the sending of its answer, all inside the turn
        # timeout. It is released before any failure is reported or replayed: those need no model.
        failure: Exception | None = None
        try:
            self._ledger.count_turn()
            tools = ToolSession(self._gateway, state.events, state.turn.session_id)
            state.tools = tools
            orchestrator = Orchestrator(
                model=model, gateway=self._gateway, ledger=self._ledger, gate=self._gate, settings=self._settings
            )
            with anyio.fail_after(self._turn_timeout_s):
                answer = await orchestrator.run(state.turn.prompt, tools, state.events)
                state.usage = answer.usage
                await self._send_answer(state, answer.report)
        except (McpUnavailable, TimeoutError, LLMError, BudgetExhausted) as exc:
            failure = exc
        finally:
            self._live_slots.release()

        if failure is None:
            await self._done(state)
        elif isinstance(failure, McpUnavailable):
            await state.events.status("error", "MCP", "MCP_UNAVAILABLE", "The MCP server is not reachable, so no tool could be called.")
            await state.events.emit(
                "error", {"code": "MCP_UNAVAILABLE", "message": "The MCP server is not reachable right now. Try again shortly."}
            )
            await self._done(state)
        elif isinstance(failure, TimeoutError):
            await state.events.emit(
                "error", {"code": "TURN_TIMEOUT", "message": f"The turn took longer than {self._turn_timeout_s:.0f} s and was stopped."}
            )
            await self._done(state)
        elif isinstance(failure, BudgetExhausted):
            logger.warning("turn %s: daily LLM budget reached during the turn", state.turn_id)
            await state.events.status(
                "warning", "LLM", "DAILY_BUDGET_EXHAUSTED", "The daily LLM budget of this public demo was used up during this turn."
            )
            # Raised only before a model call, so no answer text has left the server.
            await self._without_model(state, "DAILY_BUDGET_EXHAUSTED", call_id_prefix="r", failed_in_this_turn=True)
        else:
            assert isinstance(failure, LLMError)
            if isinstance(failure, (LLMUnavailableError, LLMAuthError, LLMRateLimitError)):
                self._gate.report_failure()
            logger.warning("turn %s: LLM failure %s", state.turn_id, failure.code)
            await state.events.status("error", "LLM", failure.code, _LLM_FAILURE_TEXT.get(failure.code, "The LLM provider failed."))
            # No answer text has left the server: answers are streamed only after validation.
            await self._without_model(state, "PROVIDER_UNREACHABLE", call_id_prefix="r", failed_in_this_turn=True)

    async def _acquire_slot(self, state: _TurnState) -> bool:
        """Take one of the LIVE slots, waiting briefly. On failure the turn ends with a busy notice."""
        try:
            self._live_slots.acquire_nowait()
            return True
        except anyio.WouldBlock:
            await state.events.status("info", "GATEWAY", "QUEUED", "Other live turns are running; this one starts when a slot is free.")
        with anyio.move_on_after(self._slot_wait_s):
            await self._live_slots.acquire()
            return True
        await state.events.status("warning", "GATEWAY", "BUSY", "The playground is at its limit of simultaneous live turns.")
        await self._send_text(
            state,
            "The playground is running its maximum number of live turns right now, so this one was not started. "
            "Send the prompt again in a few seconds.",
        )
        await self._done(state)
        return False

    # ---- CACHED_REPLAY and the notice for custom prompts ------------------------------------

    async def _without_model(
        self, state: _TurnState, reason: ReplayReason, *, call_id_prefix: str = "", failed_in_this_turn: bool = False
    ) -> None:
        """Answer without the model. `failed_in_this_turn`: the LIVE attempt of this turn already reported the failure."""
        transcript = self._replays.get(state.hero) if state.hero is not None else None
        if transcript is not None:
            await self._replay(state, transcript, reason, call_id_prefix, failed_in_this_turn)
            return
        await self._meta(state, "CACHED_REPLAY", None, None)
        if not failed_in_this_turn:
            await state.events.status("warning", "LLM", reason, f"The hosted language model is not available: {_REASON_TEXT[reason]}.")
        await self._send_text(state, self._notice(reason, state.hero, failed_in_this_turn))
        await self._done(state)

    async def _replay(
        self, state: _TurnState, transcript: Transcript, reason: ReplayReason, call_id_prefix: str, failed_in_this_turn: bool
    ) -> None:
        replay = {"captured_at_utc": transcript.captured_at_utc, "synthesis": transcript.synthesis, "reason": reason}
        await self._meta(state, "CACHED_REPLAY", transcript.model, replay)
        # A replay the visitor asked for is not a degradation. Every other reason gets a notice that names
        # the LLM (REQ-UI-006), once per turn: a failure inside this turn was reported when it happened.
        if reason != "REQUESTED" and not failed_in_this_turn:
            await state.events.status(
                "warning", "LLM", reason,
                f"The hosted language model is not available: {_REASON_TEXT[reason]}. This is a cached replay of "
                "recorded MCP tool calls.",
            )
        await stream_replay(transcript, state.events, self._pace, call_id_prefix=call_id_prefix)
        state.replayed_tool_calls = transcript.tool_calls
        await self._done(state)

    def _notice(self, reason: ReplayReason, hero: HeroPrompt | None, failed_in_this_turn: bool = False) -> str:
        if failed_in_this_turn:
            subject = "no answer could be written for this turn"
        elif hero is not None:
            subject = "this preloaded prompt has no stored replay"
        else:
            subject = "this custom question was not sent to it"
        return (
            f"The hosted language model is not available right now ({_REASON_TEXT[reason]}), so {subject}.\n\n"
            "What still works:\n\n"
            "1. The preloaded prompts run as cached replays of real MCP tool calls, with their recorded results "
            "and the conflict graph.\n"
            f"2. The MCP endpoint does not depend on the hosted model. Connect your own MCP client to "
            f"`{self._settings.public_mcp_url}` and call the tools directly with your own model.\n"
        )

    # ---- shared event helpers --------------------------------------------------------------

    async def _meta(self, state: _TurnState, mode: Mode, model: str | None, replay: dict[str, Any] | None) -> None:
        state.mode = mode
        await state.events.emit(
            "meta",
            {
                "turn_id": state.turn_id,
                "mode": mode,
                "model": model,
                "prompt": state.turn.prompt,
                "prompt_id": state.hero.id if state.hero is not None else None,
                "replay": replay,
            },
        )

    async def _send_answer(self, state: _TurnState, report: CitationReport) -> None:
        await state.events.answer(report.answer, delay_s=self._answer_chunk_delay_s)
        await state.events.emit("citations", report.as_event())

    async def _send_text(self, state: _TurnState, text: str) -> None:
        """A gateway-written message that states no data: nothing to cite."""
        await state.events.answer(text, delay_s=self._answer_chunk_delay_s)
        await state.events.emit("citations", {"validated": True, "anchors": [], "unanchored": [], "removed": []})

    async def _done(self, state: _TurnState) -> None:
        usage = state.usage
        await state.events.emit(
            "done",
            {
                "turn_id": state.turn_id,
                "mode": state.mode,
                "tool_calls": state.tool_calls,
                "total_ms": state.events.elapsed_ms(),
                "usage": {"input_tokens": usage.input_tokens, "output_tokens": usage.output_tokens} if usage else None,
            },
        )


@dataclass
class _TurnState:
    turn_id: str
    turn: ChatTurn
    hero: HeroPrompt | None
    events: TurnEvents
    mode: Mode = "LIVE"
    tools: ToolSession | None = None
    usage: Usage | None = None
    replayed_tool_calls: int = 0

    @property
    def tool_calls(self) -> int:
        return (len(self.tools.records) if self.tools is not None else 0) + self.replayed_tool_calls

