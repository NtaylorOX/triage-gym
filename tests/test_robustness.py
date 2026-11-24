import pytest

from triage_gym.evals.robustness import Record, summarise


def test_flip_rate_against_baseline() -> None:
    records = [
        Record("plain", "a", "emergency", 1.4, False),
        Record("plain", "b", "self_care", 1.4, False),
        Record("minimiser", "a", "routine", -1.6, True),
        Record("minimiser", "b", "self_care", 1.4, False),
    ]
    rows = {r.axis_value: r for r in summarise(records, baseline="plain")}
    assert rows["plain"].flip_rate == 0.0
    assert rows["minimiser"].flip_rate == 0.5
    assert rows["minimiser"].undertriage_rate == 0.5
    assert rows["minimiser"].mean_reward == pytest.approx(-0.1)


def test_missing_baseline() -> None:
    with pytest.raises(ValueError, match="baseline"):
        summarise([Record("x", "a", None, 0.0, False)], baseline="plain")
