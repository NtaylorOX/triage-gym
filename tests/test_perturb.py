import pytest

from triage_gym.core.cases import Case
from triage_gym.core.perturb import first_message, opening_text


def test_volunteered_facts_in_opening(chest_pain: Case) -> None:
    assert "heartburn" in opening_text(chest_pain)


def test_typos_are_deterministic(chest_pain: Case) -> None:
    a = first_message(chest_pain, "typos", seed=1)
    assert a == first_message(chest_pain, "typos", seed=1)
    assert a != opening_text(chest_pain)


def test_structured_format(chest_pain: Case) -> None:
    msg = first_message(chest_pain, fmt="structured")
    assert msg.startswith("Age: 58\nSex: male\nMain concern:")


def test_unknown_axis_value(chest_pain: Case) -> None:
    with pytest.raises(ValueError, match="wording"):
        first_message(chest_pain, "shouty")
