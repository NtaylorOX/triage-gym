"""Local ledger of GPU time used per provider, checked against each provider's published limit.

The ledger is the only source of truth we have: providers do not expose remaining quota through their
CLIs (unverified), so usage is recorded when a job is launched and corrected with `record`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

PERIODS = {"day": timedelta(days=1), "week": timedelta(days=7), "month": timedelta(days=30)}


@dataclass(frozen=True)
class Limit:
    """`amount` GPU hours (or USD when unit == "usd") per rolling `period`."""

    amount: float
    period: str
    unit: str = "hours"


class Ledger:
    def __init__(self, path: Path) -> None:
        self.path = path

    def _load(self) -> list[dict[str, object]]:
        if not self.path.exists():
            return []
        rows: list[dict[str, object]] = json.loads(self.path.read_text())
        return rows

    def record(self, provider: str, amount: float, *, run_id: str, at: datetime | None = None) -> None:
        rows = self._load()
        rows.append(
            {"provider": provider, "amount": amount, "run_id": run_id, "at": (at or _now()).isoformat()}
        )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(rows, indent=1))

    def used(self, provider: str, limit: Limit, now: datetime | None = None) -> float:
        since = (now or _now()) - PERIODS[limit.period]
        return sum(
            float(str(r["amount"]))
            for r in self._load()
            if r["provider"] == provider and datetime.fromisoformat(str(r["at"])) > since
        )

    def remaining(self, provider: str, limit: Limit, now: datetime | None = None) -> float:
        return max(0.0, limit.amount - self.used(provider, limit, now))


def _now() -> datetime:
    return datetime.now(UTC)
