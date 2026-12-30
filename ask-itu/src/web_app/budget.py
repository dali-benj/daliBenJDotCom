"""Daily global LLM ceiling and provider availability (REQ-QA-004, SAD ADR-008, VC-06.1).

`UsageLedger` adds the tokens of every model call to the `llm_usage` row of the current UTC day in
runtime.db. A new turn is refused LIVE mode once the day's tokens reach LLM_DAILY_TOKEN_BUDGET, or
once their cost reaches LLM_DAILY_USD_CAP (only when prices are configured). The same check runs
before every model call of a running turn, so the overshoot is at most the calls already in flight.
The ledger is global, not per visitor: it protects the owner's bill, and it stores no client address.

Not counted: a model call that is cancelled or times out before the provider reports its usage.

`LlmGate` answers one question for a new turn: may it use the model, and if not, why.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Literal

from one_itu_common.config import Settings
from one_itu_common.db import RuntimeDB

from .llm_adapter import Usage

UnavailableReason = Literal["NO_API_KEY", "DAILY_BUDGET_EXHAUSTED", "PROVIDER_UNREACHABLE"]

# After a provider failure, new turns skip the model for this long instead of each waiting for a timeout.
PROVIDER_COOLDOWN_S = 60.0


@dataclass(frozen=True)
class DayUsage:
    input_tokens: int = 0
    output_tokens: int = 0
    turns: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


def _today_utc() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%d")


class UsageLedger:
    """Token and cost counter per UTC day. Falls back to process memory when runtime.db is not writable."""

    _UPSERT = (
        "INSERT INTO llm_usage (day_utc, input_tokens, output_tokens, turns) VALUES (?, ?, ?, ?) "
        "ON CONFLICT (day_utc) DO UPDATE SET input_tokens = input_tokens + excluded.input_tokens, "
        "output_tokens = output_tokens + excluded.output_tokens, turns = turns + excluded.turns"
    )

    def __init__(self, db: RuntimeDB | None, settings: Settings) -> None:
        self._db = db
        self._settings = settings
        self._memory: dict[str, DayUsage] = {}

    def _add(self, input_tokens: int, output_tokens: int, turns: int) -> None:
        day = _today_utc()
        if self._db is not None:
            self._db.execute(self._UPSERT, (day, input_tokens, output_tokens, turns))
            return
        current = self._memory.get(day, DayUsage())
        self._memory = {  # only today's row is kept
            day: DayUsage(current.input_tokens + input_tokens, current.output_tokens + output_tokens, current.turns + turns)
        }

    def record(self, usage: Usage) -> None:
        """Called after every model call, including repair rounds and calls of turns that later fail."""
        self._add(max(0, usage.input_tokens), max(0, usage.output_tokens), 0)

    def count_turn(self) -> None:
        self._add(0, 0, 1)

    def today(self) -> DayUsage:
        day = _today_utc()
        if self._db is None:
            return self._memory.get(day, DayUsage())
        row = self._db.query_one("SELECT input_tokens, output_tokens, turns FROM llm_usage WHERE day_utc = ?", (day,))
        return DayUsage(row["input_tokens"], row["output_tokens"], row["turns"]) if row else DayUsage()

    def spent_usd(self, usage: DayUsage | None = None) -> float:
        usage = usage or self.today()
        return (
            usage.input_tokens * self._settings.llm_usd_per_mtok_input
            + usage.output_tokens * self._settings.llm_usd_per_mtok_output
        ) / 1_000_000

    def exhausted(self) -> bool:
        usage = self.today()
        if usage.total_tokens >= self._settings.llm_daily_token_budget:
            return True
        priced = self._settings.llm_usd_per_mtok_input > 0 or self._settings.llm_usd_per_mtok_output > 0
        return priced and self.spent_usd(usage) >= self._settings.llm_daily_usd_cap


class BudgetExhausted(Exception):
    """The daily ceiling was reached while a turn was running: no further model call is made for it."""


class LlmGate:
    """Decides whether a new turn may run LIVE."""

    def __init__(self, *, configured: bool, ledger: UsageLedger, cooldown_s: float = PROVIDER_COOLDOWN_S) -> None:
        self._configured = configured
        self._ledger = ledger
        self._cooldown_s = cooldown_s
        self._failed_at: float | None = None

    def unavailable_reason(self) -> UnavailableReason | None:
        if not self._configured:
            return "NO_API_KEY"
        if self._ledger.exhausted():
            return "DAILY_BUDGET_EXHAUSTED"
        if self._failed_at is not None and time.monotonic() - self._failed_at < self._cooldown_s:
            return "PROVIDER_UNREACHABLE"
        return None

    def report_failure(self) -> None:
        self._failed_at = time.monotonic()

    def report_success(self) -> None:
        self._failed_at = None
