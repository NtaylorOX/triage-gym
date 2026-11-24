"""Numbers for the training-data review: episode length, which topics get asked, what survives the gate.

    uv run python -m triage_gym.data.data_review data/sft-think-v5.jsonl --cases cases/train-v5

Uses the same case lookup and topic keywords as `data_viewer`. "Lab-gated" means every red-flag fact of an
emergency or urgent case sits behind a question about tests, vitals or an exam (read from `unlocked_by`).
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from triage_gym.data.data_viewer import TOPICS, condition_of, load_cases

GATED = re.compile(r"test|blood|result|vital|blood pressure|pulse|oxygen|exam", re.I)


def is_lab_gated(case: dict[str, Any]) -> bool:
    flags = [f for f in case["facts"] if f["kind"] == "red_flag"]
    return bool(flags) and all(GATED.search(f.get("unlocked_by", "")) for f in flags)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("data", type=Path)
    ap.add_argument("--cases", nargs="+", default=["cases/train-v5", "cases/dev-v5"])
    args = ap.parse_args(argv)
    rows = [json.loads(line) for line in args.data.read_text().splitlines() if line.strip()]
    cases = load_cases(args.cases)
    asks: dict[str, list[str]] = {}  # one entry per case (episodes of a case share it) for the survival table
    per_episode: list[tuple[str, list[str]]] = []
    for r in rows:
        a = [
            c["function"]["arguments"]["question"]
            for m in r["messages"]
            if m["role"] == "assistant"
            for c in m.get("tool_calls", [])
            if c["function"]["name"] == "ask"
        ]
        asks[r["case_id"]] = a
        per_episode.append((r["case_id"], a))
    n = Counter(len(a) for _, a in per_episode)
    print(f"{len(rows)} episodes, {len(asks)} cases, {len({condition_of(c) for c in asks})} conditions")
    print("questions per episode:", sorted(n.items()))
    print(
        "distinct question strings:",
        len({q for _, a in per_episode for q in a}),
        "of",
        sum(len(a) for _, a in per_episode),
    )

    by_gold: dict[str, list[list[str]]] = defaultdict(list)
    for cid, a in per_episode:
        if cid in cases:
            by_gold[cases[cid]["disposition"]].append(a)
    print("\nby gold level: mean questions | share of episodes asking vitals / tests / exam")
    for gold, eps in sorted(by_gold.items()):
        shares = {
            t: sum(any(re.search(p, q, re.I) for q in a) for a in eps) / len(eps) for t, p in TOPICS.items()
        }
        mean_q = statistics.mean(len(a) for a in eps)
        print(
            f"  {gold:10s} n={len(eps):4d} {mean_q:.2f} | "
            + " ".join(f"{t} {s:.2f}" for t, s in shares.items())
        )

    train_ids = {f.stem for f in Path(args.cases[0]).glob("*.yaml")}  # the first directory is the pool
    print("\nsurvival of cases in this file, by whether the red flag is behind tests/vitals/exam")
    for level in ("emergency", "urgent"):
        pool = [c for c in cases.values() if c["disposition"] == level and c["id"] in train_ids]
        for label, gated in (("lab-gated", True), ("symptom-reachable", False)):
            sel = [c for c in pool if is_lab_gated(c) == gated]
            kept = sum(c["id"] in asks for c in sel)
            print(
                f"  {level:9s} {label:18s} {kept:4d} of {len(sel):4d} cases kept "
                f"({kept / max(1, len(sel)):.0%})"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
