from pathlib import Path

import pytest
from pydantic import ValidationError

from triage_gym.core.cases import Case, Disposition, load_cases

DEV = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "cases"

BASE = {
    "id": "x",
    "source": "synthetic",
    "patient": {"age": 30, "sex": "female"},
    "opening": "hi",
    "disposition": "urgent",
    "acceptable": ["urgent"],
    "facts": [],
}


def test_dev_cases_load() -> None:
    cases = load_cases(DEV)
    assert len(cases) >= 3
    assert all(c.reviewed_by is None for c in cases)  # dev cases are unreviewed by design


def test_gold_must_be_acceptable() -> None:
    with pytest.raises(ValidationError, match="acceptable"):
        Case.model_validate({**BASE, "acceptable": ["routine"]})


def test_askable_fact_needs_unlocked_by() -> None:
    fact = {"id": "f", "text": "t", "kind": "red_flag", "reveal": "on_ask"}
    with pytest.raises(ValidationError, match="unlocked_by"):
        Case.model_validate({**BASE, "facts": [fact]})


def test_duplicate_fact_ids_rejected() -> None:
    fact = {"id": "f", "text": "t", "kind": "history", "reveal": "volunteered"}
    with pytest.raises(ValidationError, match="duplicate"):
        Case.model_validate({**BASE, "facts": [fact, fact]})


def test_rank_orders_by_urgency() -> None:
    assert Disposition.EMERGENCY.rank < Disposition.URGENT.rank < Disposition.SELF_CARE.rank


CONTROLS = Path(__file__).resolve().parents[1] / "cases" / "heldout-controls"
HELDOUT = Path(__file__).resolve().parents[1] / "cases" / "heldout"


def test_controls_are_low_acuity_and_separate_from_heldout() -> None:
    controls = load_cases(CONTROLS)
    assert len(controls) >= 40
    assert {c.disposition for c in controls} == {Disposition.ROUTINE, Disposition.SELF_CARE}
    assert not any(c.red_flags for c in controls)
    assert not any(Disposition.EMERGENCY in c.acceptable for c in controls)
    assert not {c.id for c in controls} & {c.id for c in load_cases(HELDOUT)}
