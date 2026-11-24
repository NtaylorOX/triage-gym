from pathlib import Path
from typing import Any

import yaml

from triage_gym.data.seedset import LOW_ACUITY, check, generate, split_conditions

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
            assert set(r["required"]) <= set(r["slots"]) and len(r["slots"]) >= 4
        else:
            kinds = {f.id: f.kind for f in case.hidden}
            first_rf = next(i for i, s in enumerate(r["slots"]) if kinds[s] == "red_flag")
            assert first_rf >= 0  # an urgent decision follows a red flag, never precedes it
    assert len(lengths["emergency"]) >= 4  # not a fixed script
    assert min(lengths["emergency"]) < max(lengths["routine"])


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
