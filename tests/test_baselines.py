from pathlib import Path

import pytest

from triage_gym.core.cases import Disposition
from triage_gym.core.prompts import get_prompt
from triage_gym.evals.baselines import run_floor

DEV = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "cases"


def test_always_emergency_never_undertriages(tmp_path: Path) -> None:
    r = run_floor(Disposition.EMERGENCY, DEV, str(tmp_path))
    assert r["undertriage"] == 0.0
    assert r["n_questions"] == 0.0
    assert r["red_flag_recall"] < 1.0  # it never asked, so it found no red flags


def test_always_self_care_undertriages_emergencies(tmp_path: Path) -> None:
    assert run_floor(Disposition.SELF_CARE, DEV, str(tmp_path))["undertriage"] > 0.5


def test_prompts_format_and_differ() -> None:
    zero, checklist = get_prompt("zero_shot"), get_prompt("checklist")
    assert "{max_questions}" in zero and checklist.startswith(zero)
    assert "at most 11 questions" in zero.format(max_questions=11)
    with pytest.raises(ValueError, match="prompt"):
        get_prompt("nope")


def test_balanced_reward_stops_constant_answers_winning() -> None:
    from triage_gym.core.cases import load_cases
    from triage_gym.evals.baselines import floor_summary

    cases = load_cases(DEV)
    assert floor_summary(cases, Disposition.EMERGENCY)["balanced"] < 0.2
