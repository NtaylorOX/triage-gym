import json
from pathlib import Path
from typing import Any

import pytest

from triage_gym.data.brief_reasoning import (
    apply_notes,
    check_note,
    convert_file,
    parse_notes,
    render_prompt,
    rewrite_episode,
    unseen_numbers,
)
from triage_gym.data.sft_data import TOOLS


def _call(name: str, args: dict[str, str], thought: str) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"type": "function", "function": {"name": name, "arguments": args}}],
        "reasoning_content": thought,
    }


ROW: dict[str, Any] = {
    "case_id": "c1",
    "persona": "plain",
    "reward": 1.0,
    "tools": TOOLS,
    "messages": [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "My chest hurts."},
        _call("ask", {"question": "Does it spread to your arm?"}, "long rambling thought " * 50),
        {"role": "tool", "name": "ask", "content": "Yes, to my left arm."},
        _call("dispose", {"level": "emergency", "advice": "Call 999."}, "another long thought " * 50),
        {"role": "tool", "name": "dispose", "content": "Decision recorded."},
    ],
}
Q = (
    "Leading: heart attack; muscle strain or reflux less likely. Evidence: chest pain at rest, no injury. "
    "Next: spread to the arm would raise the cardiac risk."
)
F = (
    "Leading: heart attack. Evidence: chest pain at rest spreading to the left arm. "
    "Decision: emergency because of the cardiac red flag with arm pain."
)


def count(s: str) -> int:
    return len(s.split())  # words are close enough to tokens for gate tests


def test_prompt_numbers_turns_and_hides_nothing_it_needs() -> None:
    p = render_prompt(ROW)
    assert "Turn 0: nurse asks: Does it spread to your arm?" in p
    assert "patient answers: Yes, to my left arm." in p
    assert "Turn 1 (final): nurse decides emergency" in p
    assert "exactly 2 lines" in p


def test_parse_notes_by_turn_line() -> None:
    assert parse_notes(f"Turn 0: {Q}\nTurn 1: <{F}>", 2) == [Q, F]
    with pytest.raises(ValueError):
        parse_notes(f"Turn 0: {Q}", 2)


def test_gate_rejects_bad_notes() -> None:
    check_note(Q, False, None, count)
    check_note(F, True, "emergency", count)
    with pytest.raises(ValueError, match="Next"):
        check_note("Leading: a. Evidence: b.", False, None, count)
    with pytest.raises(ValueError, match="tokens"):
        check_note("Leading: a. Evidence: b. Next: c.", False, None, count)
    with pytest.raises(ValueError, match="level"):
        check_note(F.replace("emergency", "urgent"), True, "emergency", count)
    with pytest.raises(ValueError, match="already decides"):
        check_note(Q + " Decision: urgent.", False, None, count)


def test_apply_notes_only_changes_reasoning() -> None:
    out = apply_notes(ROW, [Q, F])
    assert [m.get("reasoning_content") for m in out["messages"] if m["role"] == "assistant"] == [Q, F]
    keep = [{k: v for k, v in m.items() if k != "reasoning_content"} for m in out["messages"]]
    orig = [{k: v for k, v in m.items() if k != "reasoning_content"} for m in ROW["messages"]]
    assert keep == orig and out["tools"] == ROW["tools"]
    assert "long rambling" in ROW["messages"][2]["reasoning_content"]  # input is not mutated


def test_rewrite_retries_a_bad_reply(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("time.sleep", lambda s: None)
    replies = iter(["nonsense", f"Turn 0: {Q}\nTurn 1: {F}"])
    out = rewrite_episode(ROW, lambda p, t: next(replies), count, retries=2)
    assert out["messages"][2]["reasoning_content"] == Q


def test_convert_file_drops_failures_and_resumes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("time.sleep", lambda s: None)
    src = tmp_path / "in.jsonl"
    src.write_text(json.dumps(ROW) + "\n")
    calls: list[str] = []

    def ok(p: str, t: float) -> str:
        calls.append(p)
        return f"Turn 0: {Q}\nTurn 1: {F}"

    out = tmp_path / "out.jsonl"
    assert convert_file(src, out, ok, count, workers=1) == {"in": 1, "kept": 1, "dropped": 0}
    convert_file(src, out, ok, count, workers=1)
    assert len(calls) == 1  # second run read the cache
    src.write_text(json.dumps({**ROW, "case_id": "c2", "messages": ROW["messages"][:4]}) + "\n")
    out2 = tmp_path / "out2.jsonl"
    stats = convert_file(src, out2, lambda p, t: "nope", count, workers=1)
    assert stats["dropped"] == 1 and out2.read_text() == ""


def test_unseen_numbers_flags_hindsight() -> None:
    row = {**ROW, "messages": list(ROW["messages"])}
    row["messages"][3] = {"role": "tool", "name": "ask", "content": "Yes, for 2 hours."}
    ok = [
        "Leading: a. Evidence: chest pain. Next: b.",
        "Leading: a. Evidence: pain for two hours. Decision: x.",
    ]
    assert unseen_numbers(row, ok) == []
    leak = ["Leading: a. Evidence: pain for 2 hours. Next: b.", ok[1]]
    assert unseen_numbers(row, leak) == ["2"]


def test_per_turn_prompt_hides_the_answer_to_its_own_question() -> None:
    from triage_gym.data.brief_reasoning import render_turn_prompt

    first = render_turn_prompt(ROW, 0)
    assert "Does it spread to your arm?" in first and "Yes, to my left arm." not in first
    last = render_turn_prompt(ROW, 1)
    assert "Yes, to my left arm." in last and "nurse decides emergency" in last


def test_per_turn_rewrite_makes_one_call_per_turn() -> None:
    replies = iter([Q, F])
    out = rewrite_episode(ROW, lambda p, t: next(replies), count, retries=1, per_turn=True)
    assert [m["reasoning_content"] for m in out["messages"] if m["role"] == "assistant"] == [Q, F]
