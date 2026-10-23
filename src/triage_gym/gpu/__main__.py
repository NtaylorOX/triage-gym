"""CLI: `python -m triage_gym.gpu plan|submit|status|used`.

uv run python -m triage_gym.gpu plan job.json
uv run python -m triage_gym.gpu submit job.json --kaggle-owner NtaylorOX
"""

from __future__ import annotations

import argparse
from pathlib import Path

from triage_gym.gpu.kaggle import KaggleLauncher
from triage_gym.gpu.profiles import PROFILES
from triage_gym.gpu.quota import Ledger
from triage_gym.gpu.rotate import Launcher, plan, submit
from triage_gym.gpu.spec import JobSpec

LEDGER = Path.home() / ".triage-gym" / "quota.json"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="triage_gym.gpu")
    ap.add_argument("cmd", choices=["plan", "submit", "used"])
    ap.add_argument("job", nargs="?", help="JobSpec as JSON")
    ap.add_argument("--kaggle-owner", default="NtaylorOX")
    ap.add_argument("--workdir", type=Path, default=Path(".gpu-jobs"))
    a = ap.parse_args(argv)
    ledger = Ledger(LEDGER)
    if a.cmd == "used":
        for name, p in PROFILES.items():
            print(
                f"{name}: {ledger.remaining(name, p.limit):.1f}/{p.limit.amount} {p.limit.unit}"
                f" left per {p.limit.period}"
                f" [{p.verified}]"
            )
        return 0
    if not a.job:
        ap.error("job file required")
    spec = JobSpec.model_validate_json(Path(a.job).read_text())
    launchers: dict[str, Launcher] = {"kaggle": KaggleLauncher(a.kaggle_owner, a.workdir)}
    if a.cmd == "plan":
        print(plan(spec, ledger, launchers))
    else:
        print(*submit(spec, ledger, launchers))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
