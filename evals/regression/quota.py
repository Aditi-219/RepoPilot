"""Daily Gemini quota ledger and budget guard for regression runs."""
from __future__ import annotations

import json
import os
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

DAILY_LIMIT = 500
SAFETY_BUFFER = 30
PACIFIC_TZ = ZoneInfo("America/Los_Angeles")
DEFAULT_LEDGER_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "quota_ledger.json"
)


def today_pacific() -> str:
    return datetime.now(PACIFIC_TZ).strftime("%Y-%m-%d")


class QuotaExceededError(RuntimeError):
    """Raised when starting a run would exceed the daily Gemini budget minus buffer."""


class QuotaLedger:
    """Tracks Gemini HTTP requests per Pacific date in quota_ledger.json."""

    def __init__(
        self,
        path: str = DEFAULT_LEDGER_PATH,
        daily_limit: int = DAILY_LIMIT,
        buffer: int = SAFETY_BUFFER,
    ) -> None:
        self.path = path
        self.daily_limit = int(daily_limit)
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
