"""Hand-authored seed episodes: validate, then write cases and SFT rows.

    uv run python -m triage_gym.data.seed_hand data/seed-hand/*.yaml
    (writes cases/seed-hand/, cases/seed-hand-dev/, data/seed-hand.jsonl, data/seed-hand-dev.jsonl)

Each entry is one whole conversation written by hand by Claude: not clinician-reviewed, not model-sampled, not
templated. Format (one list item per episode):

    id: slug                 split: train | dev        p: [age, sex]
    gold: emergency | urgent | routine | self_care     acc: [levels]   (optional, default [gold])
    open: the patient's first message
    t:                       one item per question
      - th: the assistant's thought before asking (uses only what has been said so far)
        q: one question
        a: the patient's reply
        rf: true             (optional) this reply contains a red flag
    fin: {th: thought before deciding, advice: what the assistant says}

Checks (`check`): the final level is the gold level and acceptable; emergency and urgent episodes contain a red
flag reply; low-acuity episodes ask at least 4 questions and contain no red flag; no repeated question; at most 11
questions; every question is one question; thoughts are short and use no number the conversation has not shown yet;
advice uses no number the conversation has not shown (except 999, 111 and the Samaritans line). Held-out cases are
never read.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import yaml

from triage_gym.core.cases import Case, Disposition
from triage_gym.core.prompts import tool_prompt
from triage_gym.data.sft_data import TOOLS

MAX_QUESTIONS = 11
NUM = re.compile(r"\d+(?:\.\d+)?")
SAFE_NUMBERS = {"999", "111", "116", "123"}
LOW = ("routine", "self_care")


def numbers(text: str) -> set[str]:
    return set(NUM.findall(text))


def check(e: dict[str, Any]) -> list[str]:
    """Reasons to reject an authored episode; empty means it passes."""
    problems: list[str] = []
    gold = e["gold"]
    try:
        level = Disposition(e.get("fin", {}).get("level", gold))
    except ValueError:
        return [f"{e['id']}: bad level"]
    acc = [Disposition(a) for a in e.get("acc", [gold])]
    turns = e["t"]
    if level.value != gold or level not in acc:
        problems.append("final level is not the gold level")
    if not 1 <= len(turns) <= MAX_QUESTIONS:
        problems.append(f"{len(turns)} questions")
    qs = [t["q"].strip().lower() for t in turns]
    if len(set(qs)) != len(qs):
        problems.append("repeated question")
    flags = sum(bool(t.get("rf")) for t in turns)
    if gold in LOW:
        if flags:
            problems.append("low-acuity episode with a red flag")
        if len(turns) < 4:
            problems.append("low-acuity episode asks fewer than 4 questions")
    elif not flags:
        problems.append("urgent/emergency episode without a red flag reply")
    seen = numbers(e["open"]) | {str(e["p"][0])}
    for i, t in enumerate(turns):
        if t["q"].count("?") != 1 or not t["q"].strip().endswith("?"):
            problems.append(f"turn {i}: not one question")
        if not 4 <= len(t["th"].split()) <= 90:
            problems.append(f"turn {i}: thought length")
        leak = numbers(t["th"]) - seen
        if leak:
            problems.append(f"turn {i}: thought uses unseen numbers {sorted(leak)}")
        seen |= numbers(t["a"])
    fin = e["fin"]
    if numbers(fin["th"]) - seen:
        problems.append("final thought uses unseen numbers")
    if numbers(fin["advice"]) - seen - SAFE_NUMBERS:
        problems.append("advice uses unseen numbers")
    if not fin["advice"].strip():
        problems.append("empty advice")
    return problems


def to_case(e: dict[str, Any]) -> Case:
    facts = []
    for i, t in enumerate(e["t"], 1):
        facts.append(
            {
                "id": f"f{i}",
                "text": t["a"],
                "kind": "red_flag" if t.get("rf") else "supportive",
                "reveal": "on_ask",
                "unlocked_by": t["q"],
                "observable": True,
            }
        )
    return Case.model_validate(
        {
            "id": f"hand-{e['id']}",
            "source": "claude-authored",
            "reviewed_by": None,
            "patient": {"age": e["p"][0], "sex": e["p"][1]},
            "opening": e["open"],
            "disposition": e["gold"],
            "acceptable": e.get("acc", [e["gold"]]),
            "facts": facts,
            "rationale": e["fin"]["th"] + " [Written by Claude, not clinician-reviewed.]",
        }
    )


def to_row(e: dict[str, Any]) -> dict[str, Any]:
    def call(name: str, args: dict[str, str], thought: str) -> dict[str, Any]:
        return {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"type": "function", "function": {"name": name, "arguments": args}}],
            "reasoning_content": thought,
        }

    msgs: list[dict[str, Any]] = [
        {"role": "system", "content": tool_prompt(MAX_QUESTIONS, "checklist")},
        {"role": "user", "content": e["open"].strip()},
    ]
    for t in e["t"]:
        msgs.append(call("ask", {"question": t["q"].strip()}, t["th"].strip()))
        msgs.append({"role": "tool", "name": "ask", "content": t["a"].strip()})
    fin = e["fin"]
    msgs.append(call("dispose", {"level": e["gold"], "advice": fin["advice"].strip()}, fin["th"].strip()))
    msgs.append({"role": "tool", "name": "dispose", "content": "Decision recorded."})
    return {
        "case_id": f"hand-{e['id']}",
        "persona": e.get("style", "hand-written"),
        "teacher": "claude-hand-authored",
        "tools": TOOLS,
        "messages": msgs,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", type=Path, nargs="+")
    args = ap.parse_args(argv)
    entries = [e for p in args.files for e in yaml.safe_load(p.read_text())]
    ids = [e["id"] for e in entries]
    if len(ids) != len(set(ids)):
        raise SystemExit("duplicate ids")
    failed = 0
    out: dict[str, list[dict[str, Any]]] = {"train": [], "dev": []}
    for e in entries:
        bad = check(e)
        if bad:
            failed += 1
            print(f"FAIL {e['id']}: {'; '.join(bad)}")
            continue
        split = e.get("split", "train")
        cdir = Path("cases/seed-hand" if split == "train" else "cases/seed-hand-dev")
        cdir.mkdir(parents=True, exist_ok=True)
        case = to_case(e)
        (cdir / f"{case.id}.yaml").write_text(
            yaml.safe_dump(case.model_dump(mode="json"), sort_keys=False, allow_unicode=True)
        )
        out[split].append(to_row(e))
    for split, name in (("train", "data/seed-hand.jsonl"), ("dev", "data/seed-hand-dev.jsonl")):
        Path(name).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out[split]))
    n = len(out["train"]) + len(out["dev"])
    print(f"{n} pass ({len(out['train'])} train, {len(out['dev'])} dev), {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
