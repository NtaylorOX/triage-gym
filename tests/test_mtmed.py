import json

import pytest

from triage_gym.core.cases import Disposition
from triage_gym.data.mtmed import (
    Dialogue,
    Label,
    Turn,
    dialogue_id,
    parse_label,
    parse_rl_row,
    split_ids,
    to_case,
    to_episode,
    usable,
)

D = Dialogue(
    "mtm-x",
    "I have had belly pain since yesterday. (Female, 30 years old)",
    [
        Turn("Any fever?", "Yes, 39 degrees."),
        Turn("Where is the pain?", "Lower right."),
        Turn("Vomiting?", "No."),
    ],
    "Possible appendicitis.",
    "Go to hospital today.",
)
L = Label(Disposition.URGENT, [Disposition.EMERGENCY], [0], ["r1", "r2", "r3"], "final", "Go today.")


def test_case_facts_are_unlocked_by_questions() -> None:
    c = to_case(D, L)
    assert c.patient.age == 30 and c.patient.sex == "female"
    assert "(Female" not in c.opening
    assert [f.unlocked_by for f in c.facts] == ["Any fever?", "Where is the pain?", "Vomiting?"]
    assert [f.kind for f in c.facts] == ["red_flag", "supportive", "supportive"]
    assert c.acceptable == [Disposition.URGENT, Disposition.EMERGENCY]


def test_case_needs_age_and_sex() -> None:
    d = Dialogue("mtm-y", "pain", D.turns, "x", "y")
    with pytest.raises(ValueError):
        to_case(d, L)
    assert (
        to_case(
            d, Label(Disposition.URGENT, [], [], ["a", "b", "c"], "f", "a", age=40, sex="male")
        ).patient.age
        == 40
    )


def test_episode_layout_keeps_reasoning() -> None:
    ep = to_episode(D, L, "sys")
    roles = [m["role"] for m in ep["messages"]]
    assert roles == ["system", "user"] + ["assistant", "tool"] * 4
    assert ep["messages"][2]["reasoning_content"] == "r1"
    last = ep["messages"][-2]["tool_calls"][0]["function"]
    assert last["name"] == "dispose" and last["arguments"]["level"] == "urgent"
    with pytest.raises(ValueError):
        to_episode(D, Label(Disposition.URGENT, [], [], ["only one"], "f", "a"), "sys")


def test_usable_drops_shallow_and_repeated() -> None:
    assert usable(D)
    assert not usable(Dialogue("a", "x", D.turns[:2], "d", "r"))
    assert not usable(Dialogue("a", "x", [D.turns[0]] * 3, "d", "r"))


def test_parse_rl_row_joins_utterances() -> None:
    info = [{"doctor_question": ["Hello,", "How long?"], "patient_response": ["Hi.", "Three days."]}]
    d = parse_rl_row("cough", "{'diagnosis': 'cold', 'recommendation': 'rest'}", info)
    assert d.turns == [Turn("Hello, How long?", "Hi. Three days.")] and d.id == dialogue_id("cough")


def test_parse_label_rejects_wrong_reasoning_count() -> None:
    good = {
        "disposition": "urgent",
        "acceptable": ["urgent"],
        "red_flag_turns": [0, 9],
        "turn_reasoning": ["a", "b"],
        "final_reasoning": "f",
        "advice": "a",
        "age": None,
        "sex": "x",
    }
    lab = parse_label("noise " + json.dumps(good), 2)
    assert lab.red_flag_turns == [0] and lab.sex is None
    with pytest.raises(ValueError):
        parse_label(json.dumps(good), 3)


def test_split_is_stable_and_disjoint() -> None:
    ids = [f"mtm-{i}" for i in range(2000)]
    t1, v1 = split_ids(ids)
    t2, v2 = split_ids(reversed(ids))
    assert (t1, v1) == (t2, v2) and not t1 & v1 and 50 < len(v1) < 150
