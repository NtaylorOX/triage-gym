import pytest

from triage_gym.core.cases import Case, Disposition
from triage_gym.core.scoring import (
    QUESTION_COST,
    balanced_reward,
    disposition_score,
    red_flag_recall,
    score_episode,
    triage_error,
)

E, U, R, S = Disposition.EMERGENCY, Disposition.URGENT, Disposition.ROUTINE, Disposition.SELF_CARE


def _case(gold: Disposition, acceptable: list[Disposition]) -> Case:
    return Case.model_validate(
        {
            "id": "c",
            "source": "t",
            "patient": {"age": 30, "sex": "male"},
            "opening": "o",
            "disposition": gold,
            "acceptable": acceptable,
            "facts": [],
        }
    )


@pytest.mark.parametrize(
    ("gold", "predicted", "expected"),
    [
        (U, U, 1.0),
        (U, E, -0.5),  # over by 1 (reward v3)
        (R, E, -1.0),  # over by 2 or more (reward v3)
        (U, R, -1.0),  # under by 1
        (U, S, -2.0),  # under by 2
        (E, U, -2.0),  # missed emergency
        (U, None, -2.0),  # no disposition
    ],
)
def test_disposition_matrix(gold: Disposition, predicted: Disposition | None, expected: float) -> None:
    assert disposition_score(_case(gold, [gold]), predicted) == expected


def test_acceptable_range_counts_as_correct() -> None:
    case = _case(S, [S, R])
    assert disposition_score(case, R) == 1.0
    assert disposition_score(case, U) == -0.5  # over by 1 from the most urgent acceptable level
    assert triage_error(case, E) == "over"


def test_red_flag_recall(chest_pain: Case, sore_throat: Case) -> None:
    assert red_flag_recall(chest_pain, []) == 0.0
    assert red_flag_recall(chest_pain, ["radiation", "smoker"]) == pytest.approx(1 / 3)
    assert red_flag_recall(sore_throat, []) == 1.0  # no red flags in the case


def test_reward_combines_components(chest_pain: Case) -> None:
    s = score_episode(chest_pain, E, ["radiation", "sweating", "exertion"], n_questions=4)
    assert s.reward == pytest.approx(1.0 + 0.5 * 1.0 - QUESTION_COST * 4)
    assert s.error == "correct"


def test_no_red_flag_bonus_without_red_flags(sore_throat: Case) -> None:
    s = score_episode(sore_throat, Disposition.SELF_CARE, [], n_questions=2)
    assert s.red_flag_recall == 1.0  # nothing to miss, recall stays 1.0
    assert s.reward == pytest.approx(1.0 - QUESTION_COST * 2)  # but no bonus is paid


def test_balanced_reward_weights_classes_equally() -> None:
    rows = [(Disposition.EMERGENCY, 1.0)] * 9 + [(Disposition.SELF_CARE, -1.0)]
    assert balanced_reward(rows) == 0.0  # the plain mean would be 0.8


def test_balanced_reward_rejects_empty() -> None:
    with pytest.raises(ValueError):
        balanced_reward([])
