"""Token-length statistics for SFT episode files (CPU only, tokenizer only).

    uv run python -m triage_gym.data.sft_stats data/sft-think.jsonl data/sft-brief.jsonl

Renders every episode with the model's own chat template, thinking on, exactly as `train.py` does, and reports
how many tokens the model itself writes, how many of those are reasoning, and how much of the 4,096-token
whole-episode GRPO cap (`rl.max_completion_length`) an episode would use if it were rolled out like this.
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections.abc import Sequence
from pathlib import Path
from typing import Any

GRPO_CAP = 4096


def _pct(xs: Sequence[float], q: float) -> float:
    s = sorted(xs)
    return s[min(len(s) - 1, int(q * len(s)))] if s else 0.0


def episode_tokens(row: dict[str, Any], tokenizer: Any) -> dict[str, int]:
    """Token counts of one episode. `rollout` is everything after the opening prompt (system prompt and tool
    schemas excluded): model turns plus patient replies, the part the GRPO cap counts."""
    msgs, tools = row["messages"], row.get("tools")
    kw: dict[str, Any] = {"tools": tools, "tokenize": False, "enable_thinking": True}
    full = tokenizer.apply_chat_template(msgs, **kw)
    opening = tokenizer.apply_chat_template(msgs[:2], add_generation_prompt=True, **kw)
    reasoning = [m.get("reasoning_content") or "" for m in msgs if m["role"] == "assistant"]
    reasoning_tokens = [len(tokenizer(r, add_special_tokens=False)["input_ids"]) for r in reasoning]
    return {
        "total": len(tokenizer(full, add_special_tokens=False)["input_ids"]),
        "rollout": len(tokenizer(full[len(opening) :], add_special_tokens=False)["input_ids"]),
        "turns": len(reasoning),
        "reasoning": sum(reasoning_tokens),
        "max_turn_reasoning": max(reasoning_tokens, default=0),
        "min_turn_reasoning": min(reasoning_tokens, default=0),
    }


def summarise(rows: Sequence[dict[str, Any]], tokenizer: Any) -> dict[str, Any]:
    eps = [episode_tokens(r, tokenizer) for r in rows]
    per_turn = [e["reasoning"] / e["turns"] for e in eps if e["turns"]]
    rollout = [e["rollout"] for e in eps]
    questions = [
        c["function"]["arguments"]["question"]
        for r in rows
        for m in r["messages"]
        for c in m.get("tool_calls", [])
        if c["function"]["name"] == "ask"
    ]
    return {
        "episodes": len(rows),
        "turns_per_episode_median": statistics.median(e["turns"] for e in eps),
        "reasoning_tokens_per_turn_median": round(statistics.median(per_turn), 1),
        "reasoning_tokens_per_turn_p95": round(_pct(per_turn, 0.95), 1),
        "reasoning_tokens_per_turn_max": max(e["max_turn_reasoning"] for e in eps),
        "rollout_tokens_median": statistics.median(rollout),
        "rollout_tokens_p95": _pct(rollout, 0.95),
        "rollout_tokens_max": max(rollout),
        "share_over_grpo_cap": round(sum(x > GRPO_CAP for x in rollout) / len(rollout), 3),
        "reasoning_share_of_rollout": round(sum(e["reasoning"] for e in eps) / sum(rollout), 3),
        "ask_calls": len(questions),
        "distinct_questions": len({q.strip().lower() for q in questions}),
    }


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--tokenizer", default="Qwen/Qwen3.5-2B")
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args(argv)
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    out = {}
    for f in args.files:
        rows = [json.loads(line) for line in f.read_text().splitlines() if line.strip()]
        out[str(f)] = summarise(rows, tok)
        print(f, json.dumps(out[str(f)], indent=2))
    if args.json_out:
        args.json_out.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
