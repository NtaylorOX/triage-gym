"""Hard spend guard for Modal: the free credit is $30/month and must never be exceeded.

Layers, outermost first:
1. Modal's own workspace budget (set it, see docs/gpu-rotation.md). Modal's budgets page calls it a hard
   cap that stops workloads once out-of-pocket charges would start.
2. This module, before any launch: GPU allowlist, a per-job time and dollar ceiling, and a refusal when
   month-to-date (local ledger) plus this job would pass MONTHLY_CAP_USD.
3. In the generated app: `timeout` equal to the planned hours (Modal kills the function), one container
   at most, and no retries (a retry would bill a second attempt).

The ledger is a local estimate, so layer 1 is the real protection. `MARGIN` pads the GPU-only price for
CPU, memory and startup, which Modal bills separately (rates not checked, unverified).
"""

from __future__ import annotations

from triage_gym.gpu.gpus import GPUS
from triage_gym.gpu.spec import JobSpec

MONTHLY_CAP_USD = 25.0
MAX_JOB_HOURS = 6.0
MAX_JOB_USD = 12.0
MARGIN = 1.25
ALLOWED_GPUS = frozenset({"T4", "L4", "A10", "L40S", "A100-40GB", "A100-80GB"})


class SpendGuardError(RuntimeError):
    pass


def estimate(spec: JobSpec) -> float:
    """Worst-case dollars for one session: the timeout runs in full at the GPU's price plus margin."""
    return round(spec.expected_hours * GPUS[spec.gpu][1] * MARGIN, 2)


def check(spec: JobSpec, month_to_date: float) -> float:
    """Return the job estimate, or raise SpendGuardError saying why the launch is refused."""
    if spec.gpu not in ALLOWED_GPUS:
        raise SpendGuardError(f"GPU {spec.gpu!r} is not in the allowlist {sorted(ALLOWED_GPUS)}")
    if spec.expected_hours > MAX_JOB_HOURS:
        raise SpendGuardError(
            f"expected_hours {spec.expected_hours} exceeds the {MAX_JOB_HOURS} h per-job limit"
        )
    cost = estimate(spec)
    if cost > MAX_JOB_USD:
        raise SpendGuardError(f"estimated ${cost} exceeds the ${MAX_JOB_USD} per-job limit")
    if month_to_date + cost > MONTHLY_CAP_USD:
        raise SpendGuardError(
            f"month-to-date ${month_to_date:.2f} + ${cost} would pass the ${MONTHLY_CAP_USD:.0f} cap"
        )
    return cost
