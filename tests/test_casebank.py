from pathlib import Path
from typing import Any

import yaml

from triage_gym.data.casebank import generate, split_conditions
from triage_gym.data.episode_gate import AuthoredEpisode, Turn, check_episode

LIB = sorted(Path("data/conditions").glob("*.yaml"))


def _conds() -> list[dict[str, Any]]:
    return [c for p in LIB for c in yaml.safe_load(p.read_text())]


def test_split_is_by_condition_and_balanced() -> None:
    train, dev = split_conditions(_conds())
    assert not {c["id"] for c in train} & {c["id"] for c in dev}
    assert {c["gold"] for c in dev} == {"emergency", "urgent", "routine", "self_care"}


def test_generated_episodes_pass_gate_and_never_under_triage() -> None:
    train, _ = split_conditions(_conds())
    cases, episodes, _ = generate(train[:6], per=3, seed=1)
    by_id = {c.id: c for c in cases}
    assert len(cases) == 18
    for e in episodes:
        case = by_id[e["case"]]
        ep = AuthoredEpisode(
            e["case"],
            [Turn(t["ask"], t["reveals"]) for t in e["turns"]],
            e["dispose"]["level"],
            e["dispose"]["advice"],
        )
        assert check_episode(case, ep) == []
        assert len(ep.turns) == 9


def test_emergency_openings_have_no_obvious_alarm_words() -> None:
    alarms = ("can't breathe", "cannot breathe", "crushing", "999", "collapsed", "unconscious")
    for c in _conds():
        if c["gold"] in ("emergency", "urgent"):
            for o in c["open"]:
                assert not any(a in o.lower() for a in alarms), (c["id"], o)
