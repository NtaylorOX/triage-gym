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


def disposition_score(case: Case, predicted: Disposition | None) -> float:
    """Asymmetric: undertriage costs more than overtriage, and a missed emergency scores -2."""
    if predicted is None:
        return FORMAT_FAILURE
    if predicted in case.acceptable:
        return 1.0
    most_urgent_ok = min(d.rank for d in case.acceptable)
    least_urgent_ok = max(d.rank for d in case.acceptable)
    if predicted.rank < most_urgent_ok:  # more urgent than needed: overtriage
        return 0.5 if most_urgent_ok - predicted.rank == 1 else 0.0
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

    @property
    def reward(self) -> float:
        return self.disposition + RED_FLAG_WEIGHT * self.red_flag_recall - QUESTION_COST * self.n_questions


def score_episode(
    case: Case, predicted: Disposition | None, revealed: Collection[str], n_questions: int
) -> EpisodeScore:
    return EpisodeScore(
        disposition=disposition_score(case, predicted),
        red_flag_recall=red_flag_recall(case, revealed),
        n_questions=n_questions,
        error=triage_error(case, predicted),
    )
