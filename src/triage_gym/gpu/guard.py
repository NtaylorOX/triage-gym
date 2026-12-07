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
ALLOWED_GPUS = frozenset({"T4", "L4", "A10", "L40S", "A100-40GB"})
# 80 GB cards are for 7B-8B GRPO (policy + colocated vLLM + simulator on one GPU). They get their own, shorter
# limits: at most BIG_MAX_JOB_HOURS and BIG_MAX_JOB_USD worst case per job, and the monthly cap still applies.
BIG_GPUS = frozenset({"A100-80GB", "H100"})
BIG_MAX_JOB_HOURS = 4.5
BIG_MAX_JOB_USD = 22.0


class SpendGuardError(RuntimeError):
    pass


def estimate(spec: JobSpec) -> float:
    """Worst-case dollars for one session: the timeout runs in full at the GPU's price plus margin."""
    return round(spec.expected_hours * GPUS[spec.gpu][1] * MARGIN, 2)


def check(spec: JobSpec, month_to_date: float) -> float:
    """Return the job estimate, or raise SpendGuardError saying why the launch is refused."""
    big = spec.gpu in BIG_GPUS
    if spec.gpu not in ALLOWED_GPUS | BIG_GPUS:
        raise SpendGuardError(f"GPU {spec.gpu!r} is not in the allowlist {sorted(ALLOWED_GPUS | BIG_GPUS)}")
    max_hours, max_usd = (BIG_MAX_JOB_HOURS, BIG_MAX_JOB_USD) if big else (MAX_JOB_HOURS, MAX_JOB_USD)
    if spec.expected_hours > max_hours:
        raise SpendGuardError(f"expected_hours {spec.expected_hours} exceeds the {max_hours} h per-job limit")
    cost = estimate(spec)
    if cost > max_usd:
        raise SpendGuardError(f"estimated ${cost} exceeds the ${max_usd} per-job limit")
    if month_to_date + cost > MONTHLY_CAP_USD:
        raise SpendGuardError(
            f"month-to-date ${month_to_date:.2f} + ${cost} would pass the ${MONTHLY_CAP_USD:.0f} cap"
        )
    return cost
