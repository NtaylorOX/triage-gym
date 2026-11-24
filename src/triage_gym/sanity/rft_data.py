"""Rejection-sampling SFT rows from GSM8K Inspect logs: keep correct episodes, at most `k` per problem.

    uv run python -m triage_gym.sanity.rft_data logs/sanity-train/*.eval --out data/rft.jsonl

Rows have the layout `train.py` reads (`messages` with assistant `tool_calls`, plus `tools`), so the same SFT
code trains on them. Rejection-sampled fine-tuning (RFT) is a published recipe; here it plays the part
the authored episodes play for triage: a warm start before RL.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from triage_gym.sanity.math_env import STOP_REPLY, TOOLS


def with_stop_turn(row: dict[str, Any]) -> dict[str, Any]:
    """Append the closing assistant turn that ends an episode: a reply with no tool call.

    Without it the SFT model never learns to stop after `submit`, and TRL's rollout loop (which only ends when
    the model stops calling tools) runs every episode to the length cap (docs/sanity-gsm8k.md).
    """
    msgs = row["messages"]
    if msgs[-1]["role"] == "tool":
        return {**row, "messages": [*msgs, {"role": "assistant", "content": STOP_REPLY}]}
    return row


def rows_from_logs(paths: Iterable[str], per_problem: int = 2) -> list[dict[str, Any]]:
    from inspect_ai.log import read_eval_log

    from triage_gym.data.sft_data import log_message

    rows: list[dict[str, Any]] = []
    kept: dict[str, int] = {}
    for path in paths:
        for s in read_eval_log(path).samples or []:
            score = (s.scores or {}).get("gsm8k_score")
            ep = s.metadata.get("episode", {})
            full = kept.get(str(s.id), 0) >= per_problem
            if score is None or score.value != 1.0 or ep.get("n_invalid", 0) or full:
                continue
            msgs = [log_message(m) for m in s.messages]
            if any(m["role"] == "assistant" and "tool_calls" not in m for m in msgs):
                continue
            kept[str(s.id)] = kept.get(str(s.id), 0) + 1
            rows.append(with_stop_turn({"case_id": str(s.id), "tools": TOOLS, "messages": msgs}))
    return rows


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("logs", nargs="*")
    ap.add_argument("--restop", type=Path, help="instead of logs: add stop turns to an existing rows file")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--per-problem", type=int, default=2)
    args = ap.parse_args(argv)
    if args.restop:
        rows = [
            with_stop_turn(json.loads(line)) for line in args.restop.read_text().splitlines() if line.strip()
        ]
    else:
        rows = rows_from_logs(args.logs, args.per_problem)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"{len(rows)} rows from {len({r['case_id'] for r in rows})} problems -> {args.out}")


if __name__ == "__main__":
    main()
