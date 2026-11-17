from pathlib import Path
from typing import Any

import yaml

from triage_gym.seedset import LOW_ACUITY, check, generate, split_conditions

LIB = sorted(Path("data/conditions").glob("*.yaml")) + sorted(Path("data/conditions-v6").glob("*.yaml"))


def _conds() -> list[dict[str, Any]]:
    return [c for p in LIB for c in yaml.safe_load(p.read_text())]


def _make(per: int = 2) -> tuple[list[Any], list[dict[str, Any]]]:
    train, _ = split_conditions(_conds())
    cases, rows, rejected = generate(train, per=per, seed=3)
    assert not rejected
    return cases, rows


def test_rows_pass_gate_and_length_follows_the_case() -> None:
    cases, rows = _make()
    by_id = {c.id: c for c in cases}
    lengths: dict[str, set[int]] = {}
    for r in rows:
        case = by_id[r["case_id"]]
        assert check(r, case) == []
        lengths.setdefault(case.disposition.value, set()).add(len(r["slots"]))
        if case.disposition.value in LOW_ACUITY:
            assert "vitals" in r["slots"] and len(r["slots"]) >= 7
        else:
            assert "vitals" in r["slots"]  # an urgent decision never skips the observations
    assert len(lengths["emergency"]) >= 4  # not a fixed script
    assert min(lengths["emergency"]) < min(lengths["routine"])


def test_reasoning_and_advice_use_only_what_was_revealed() -> None:
    cases, rows = _make()
    by_id = {c.id: c for c in cases}
    for r in rows:
        case = by_id[r["case_id"]]
        shown = {f.text for f in case.volunteered}
        hidden = {f.id: f.text for f in case.hidden}
        unseen = {t for i, t in hidden.items() if i not in r["slots"]}
        seen_tools = [m["content"] for m in r["messages"] if m["role"] == "tool"]
        assert set(seen_tools) - {"Decision recorded."} <= {hidden[s] for s in r["slots"]}
        for m in r["messages"]:
            if m["role"] != "assistant":
                continue
            call = m["tool_calls"][0]["function"]
            text = m["reasoning_content"] + " " + " ".join(str(v) for v in call["arguments"].values())
            for t in unseen - shown:
                assert t.rstrip(".") not in text, (r["case_id"], t)
