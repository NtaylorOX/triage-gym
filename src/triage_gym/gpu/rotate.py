"""Pick the next provider with enough quota and launch; the job resumes from the Hub by itself."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
from typing import Protocol

from triage_gym.gpu.profiles import PROFILES, Profile
from triage_gym.gpu.quota import Ledger
from triage_gym.gpu.spec import JobSpec

ORDER = ["kaggle", "modal", "lightning", "colab"]  # TODO(you): preference order


class Launcher(Protocol):
    name: str

    def launch(self, spec: JobSpec) -> str: ...


def fits(profile: Profile, spec: JobSpec) -> bool:
    return profile.vram_gb >= spec.min_vram_gb and (profile.internet or not spec.needs_internet)


def cost(profile: Profile, spec: JobSpec) -> float:
    """Quota units one session consumes: hours, or dollars at an assumed $0.80/h (L4-class)."""
    hours = min(spec.expected_hours, profile.session_hours)
    return hours * (0.8 if profile.limit.unit == "usd" else 1.0)


def plan(
    spec: JobSpec, ledger: Ledger, launchers: Mapping[str, Launcher], now: datetime | None = None
) -> list[str]:
    """Providers that can take the next session now, best first."""
    out = []
    for name in ORDER:
        p = PROFILES[name]
        if (
            name in launchers
            and p.headless
            and fits(p, spec)
            and ledger.remaining(name, p.limit, now) >= cost(p, spec)
        ):
            out.append(name)
    return out


def submit(
    spec: JobSpec, ledger: Ledger, launchers: Mapping[str, Launcher], now: datetime | None = None
) -> tuple[str, str]:
    options = plan(spec, ledger, launchers, now)
    if not options:
        raise RuntimeError("no provider has enough quota; wait for a reset or add a launcher")
    name = options[0]
    handle = launchers[name].launch(spec)
    ledger.record(name, cost(PROFILES[name], spec), run_id=spec.run_id, at=now)
    return name, handle
