"""Daily Gemini quota ledger and budget guard for regression runs."""
from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime
from typing import Any, Callable
from zoneinfo import ZoneInfo

DEFAULT_DAILY_LIMIT = 400
DAILY_LIMIT = DEFAULT_DAILY_LIMIT
SAFETY_BUFFER = 30
DEFAULT_RPM_LIMIT = float(os.getenv("EVAL_RPM_LIMIT", "11"))
PACIFIC_TZ = ZoneInfo("America/Los_Angeles")
DEFAULT_LEDGER_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "quota_ledger.json"
)


def resolve_daily_limit(
    daily_limit: int | None = None,
    allow_higher_cap: bool = False,
) -> int:
    """Resolve daily Gemini cap (default 400). Raises if env > 400 without allow_higher_cap."""
    env_raw = os.getenv("EVAL_DAILY_LIMIT", "").strip()
    if daily_limit is not None:
        resolved = int(daily_limit)
    elif env_raw:
        resolved = int(env_raw)
    else:
        resolved = DEFAULT_DAILY_LIMIT

    if resolved > DEFAULT_DAILY_LIMIT:
        if not allow_higher_cap:
            raise ValueError(
                f"Configured daily limit ({resolved}) exceeds default max ({DEFAULT_DAILY_LIMIT}). "
                f"Pass --allow-higher-cap explicitly to override."
            )
        print(
            f"WARNING: Daily Gemini limit overridden to {resolved} (> default max {DEFAULT_DAILY_LIMIT})!",
            file=sys.stderr,
        )
    return resolved


def today_pacific() -> str:
    return datetime.now(PACIFIC_TZ).strftime("%Y-%m-%d")


class QuotaExceededError(RuntimeError):
    """Raised when starting a run would exceed the daily Gemini budget minus buffer."""


class QuotaLedger:
    """Tracks Gemini HTTP requests per Pacific date in quota_ledger.json."""

    def __init__(
        self,
        path: str = DEFAULT_LEDGER_PATH,
        daily_limit: int | None = None,
        buffer: int = SAFETY_BUFFER,
        allow_higher_cap: bool = False,
    ) -> None:
        self.path = path
        self.daily_limit = resolve_daily_limit(daily_limit, allow_higher_cap=allow_higher_cap)
        self.buffer = int(buffer)
        self.data: dict[str, Any] = self._load()

    def _load(self) -> dict[str, Any]:
        if os.path.exists(self.path):
            with open(self.path, encoding="utf-8") as f:
                return json.load(f)
        return {"daily_limit": self.daily_limit, "buffer": self.buffer, "dates": {}}

    def _save(self) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(self.data, f, indent=2)

    def used_on(self, date_str: str | None = None) -> int:
        d = date_str or today_pacific()
        day_entry = self.data.get("dates", {}).get(d, {})
        return int(day_entry.get("total_requests", 0))

    def remaining_budget(self, date_str: str | None = None) -> int:
        return max(0, (self.daily_limit - self.buffer) - self.used_on(date_str))

    def check_budget(self, estimated_cost: int, date_str: str | None = None) -> None:
        d = date_str or today_pacific()
        used = self.used_on(d)
        cap = self.daily_limit - self.buffer
        if used + int(estimated_cost) > cap:
            raise QuotaExceededError(
                f"Quota guard refused start for {d}: used={used} + est={estimated_cost} "
                f"> safe_cap={cap} ({self.daily_limit} - {self.buffer} buffer)."
            )

    def record(
        self,
        suite: str,
        run_id: str,
        requests_used: int,
        date_str: str | None = None,
    ) -> int:
        d = date_str or today_pacific()
        dates = self.data.setdefault("dates", {})
        day_entry = dates.setdefault(d, {"total_requests": 0, "runs": []})
        day_entry["runs"].append({
            "timestamp": datetime.now(PACIFIC_TZ).isoformat(),
            "suite": suite,
            "run_id": run_id,
            "requests": int(requests_used),
        })
        day_entry["total_requests"] = sum(int(r["requests"]) for r in day_entry["runs"])
        self._save()
        return int(day_entry["total_requests"])


class RpmRateLimiter:
    """Client-side pacing helper to stay under Gemini free-tier RPM limits.

    Supports multi-call steps (e.g. a live-endpoint question that performs
    multiple LLM tool-rounds) via `mark_calls(n)` after the step completes.
    """

    def __init__(
        self,
        rpm: float = DEFAULT_RPM_LIMIT,
        clock: Callable[[], float] = time.monotonic,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        self.rpm = float(rpm)
        self.min_interval_s = (60.0 / self.rpm) if self.rpm > 0 else 0.0
        self._clock = clock
        self._sleeper = sleeper
        self._next_allowed_at: float | None = None
        self._last_step_start: float | None = None
        self.total_sleep_s: float = 0.0

    def wait_if_needed(self) -> float:
        """Sleep until the next request window opens, then mark step start."""
        now = self._clock()
        slept = 0.0
        if self.min_interval_s > 0 and self._next_allowed_at is not None:
            delay = self._next_allowed_at - now
            if delay > 0:
                self._sleeper(delay)
                slept = delay
                self.total_sleep_s += delay
                now = self._clock()
        self._last_step_start = now
        self._next_allowed_at = now + self.min_interval_s
        return slept

    def mark_calls(self, llm_calls: int) -> None:
        """Adjust next_allowed_at when a single step made multiple LLM calls."""
        if self.min_interval_s <= 0 or llm_calls <= 1:
            return
        anchor = self._last_step_start if self._last_step_start is not None else self._clock()
        self._next_allowed_at = max(
            self._next_allowed_at or 0.0,
            anchor + int(llm_calls) * self.min_interval_s,
        )

