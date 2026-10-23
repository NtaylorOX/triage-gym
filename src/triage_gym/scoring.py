"""Pure scoring functions. See docs/environment-design.md, section 4.

No model calls here: everything is computed from the case, the agent's disposition and the fact ledger.
"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass

from triage_gym.cases import Case, Disposition

QUESTION_COST = 0.03
RED_FLAG_WEIGHT = 0.5
FORMAT_FAILURE = -2.0

# Reward v2 (2026-10-23). Version 1 never punished over-triage and gave the red-flag bonus on cases with
# no red flags, so "always say emergency" had the highest reward on the dev cases (docs/baselines.md).
# To revert to v1 set OVER_TRIAGE_FAR = 0.0 and BONUS_ONLY_WITH_RED_FLAGS = False.
OVER_TRIAGE_NEAR = 0.5  # one level more urgent than needed
OVER_TRIAGE_FAR = -0.5  # two or more levels more urgent than needed
BONUS_ONLY_WITH_RED_FLAGS = True


def disposition_score(case: Case, predicted: Disposition | None) -> float:
    """Asymmetric: undertriage costs more than overtriage, and a missed emergency scores -2."""
    if predicted is None:
        return FORMAT_FAILURE
    if predicted in case.acceptable:
        return 1.0
    most_urgent_ok = min(d.rank for d in case.acceptable)
    least_urgent_ok = max(d.rank for d in case.acceptable)
    if predicted.rank < most_urgent_ok:  # more urgent than needed: overtriage
        return OVER_TRIAGE_NEAR if most_urgent_ok - predicted.rank == 1 else OVER_TRIAGE_FAR
    if Disposition.EMERGENCY in case.acceptable:  # missed emergency
        return -2.0
    return -1.0 if predicted.rank - least_urgent_ok == 1 else -2.0


def triage_error(case: Case, predicted: Disposition | None) -> str:
    """'correct', 'over', 'under' or 'none' (no valid disposition)."""
    if predicted is None:
        return "none"
    if predicted in case.acceptable:
        return "correct"
    return "over" if predicted.rank < min(d.rank for d in case.acceptable) else "under"


def red_flag_recall(case: Case, revealed: Collection[str]) -> float:
    """Share of the case's red flags that ended up in the ledger. 1.0 if the case has none."""
    flags = {f.id for f in case.red_flags}
    if not flags:
        return 1.0
    return len(flags & set(revealed)) / len(flags)


@dataclass(frozen=True)
class EpisodeScore:
    disposition: float
    red_flag_recall: float
    n_questions: int
    error: str
    has_red_flags: bool = True

    @property
    def reward(self) -> float:
        bonus = RED_FLAG_WEIGHT * self.red_flag_recall
        if BONUS_ONLY_WITH_RED_FLAGS and not self.has_red_flags:
            bonus = 0.0
        return self.disposition + bonus - QUESTION_COST * self.n_questions


def score_episode(
    case: Case, predicted: Disposition | None, revealed: Collection[str], n_questions: int
) -> EpisodeScore:
    return EpisodeScore(
        disposition=disposition_score(case, predicted),
        red_flag_recall=red_flag_recall(case, revealed),
        n_questions=n_questions,
        error=triage_error(case, predicted),
        has_red_flags=bool(case.red_flags),
    )
