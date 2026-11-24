from dataclasses import replace
from pathlib import Path

import pytest

from triage_gym.core.cases import load_case
from triage_gym.data.episode_gate import AuthoredEpisode, Turn, check_episode, load_episodes, main, to_row

ROOT = Path(__file__).resolve().parents[1]
CASES = ROOT / "tests" / "fixtures" / "cases"
CASE = load_case(CASES / "train-suddenly-breathless-with-cal-11.yaml")
GOOD = AuthoredEpisode(
    case_id=CASE.id,
    turns=[
        Turn("Do you have any swelling or pain in your legs?", ["calf_swelling"]),
        Turn("How did the breathlessness start?", ["sudden_breathlessness"]),
    ],
    level="emergency",
    advice="Call 999.",
)


def test_good_episode_passes_and_builds_tool_rows() -> None:
    assert check_episode(CASE, GOOD) == []
    row = to_row(CASE, GOOD)
    roles = [m["role"] for m in row["messages"]]
    assert roles[:2] == ["system", "user"] and roles[-2:] == ["assistant", "tool"]
    assert "swollen" in row["messages"][3]["content"]


@pytest.mark.parametrize(
    ("bad", "expected"),
    [
        (replace(GOOD, level="routine"), "not acceptable"),
        (replace(GOOD, level="urgent"), "less urgent than gold"),
        (replace(GOOD, level="maybe"), "no valid decision"),
        (replace(GOOD, turns=GOOD.turns[:1]), "red flags never asked"),
        (replace(GOOD, turns=[*GOOD.turns, Turn("Any chest pain?", ["not_a_fact"])]), "not a hidden fact"),
        (replace(GOOD, turns=[*GOOD.turns, GOOD.turns[0]]), "repeated question"),
        (replace(GOOD, advice=" "), "empty advice"),
    ],
)
def test_gate_rejects(bad: AuthoredEpisode, expected: str) -> None:
    assert any(expected in p for p in check_episode(CASE, bad))


def test_pilot_episodes_pass_and_sealed_cases_are_refused(tmp_path: Path) -> None:
    for ep in load_episodes(ROOT / "data" / "pilot" / "episodes.yaml"):
        assert check_episode(load_case(ROOT / "cases" / "train" / f"{ep.case_id}.yaml"), ep) == []
    with pytest.raises(SystemExit):
        main([str(ROOT / "data" / "pilot" / "episodes.yaml"), "--cases", str(ROOT / "cases" / "heldout")])
