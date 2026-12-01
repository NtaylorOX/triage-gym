"""Offline diagnosis of a finished GRPO run, from files the run already saved (no GPU, no Modal).

    python scripts/analyse_run.py <run folder> [--hub-repo NTaylor/triage-gym-checkpoints/modal-runs/<run id>]

Reads `grpo/checkpoint-*/trainer_state.json`, `eval-base.json`, `eval-grpo.json` and `transcripts/*.jsonl`.
Prints: reward trend and its noise, the learning-rate schedule, how many logged rollout groups differ only in
question count, and a paired dev comparison with a bootstrap that resamples whole conditions (cases of one
condition are near-copies, so resampling single cases overstates the sample size).
"""

# ruff: noqa: E501
from __future__ import annotations

import argparse
import json
import random
import re
import statistics as st
from collections import defaultdict
from pathlib import Path
from typing import Any


def jl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def training_curve(run: Path) -> None:
    state = max(
        run.glob("grpo/checkpoint-*/trainer_state.json"), key=lambda p: int(p.parent.name.split("-")[1])
    )
    log = json.loads(state.read_text())["log_history"]
    rew = [x["reward"] for x in log]
    print(f"steps {len(log)}; mean reward {st.mean(rew):.3f}; per-step SD {st.pstdev(rew):.3f}")
    print("block-of-10 mean reward:", [round(st.mean(rew[i : i + 10]), 2) for i in range(0, len(rew), 10)])
    print(
        f"SE of a 20-step mean: {st.pstdev(rew) / 20**0.5:.3f}  (steps 61-80: {st.mean(rew[60:80]):.2f}, 81-100: {st.mean(rew[80:]):.2f})"
    )
    lr = [x["learning_rate"] for x in log]
    print(f"lr share spent in last 20 steps: {sum(lr[80:]) / sum(lr):.1%}; lr at step 80: {lr[79]:.1e}")
    for k in (
        "entropy",
        "grad_norm",
        "frac_reward_zero_std",
        "clip_ratio/region_mean",
        "completions/clipped_ratio",
    ):
        print(
            f"{k}: first 20 {st.mean(x[k] for x in log[:20]):.4g}, last 20 {st.mean(x[k] for x in log[-20:]):.4g}"
        )


def level(ep: dict[str, Any]) -> str | None:
    for m in ep["completion"]:
        for t in m.get("tool_calls") or []:
            if t["function"]["name"] == "dispose":
                a = t["function"]["arguments"]
                return str((json.loads(a) if isinstance(a, str) else a)["level"])
    return None


def tie_groups(run: Path) -> None:
    by: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in jl(run / "transcripts" / "grpo-train.jsonl"):
        by[r["call"]].append(r)
    same = [g for g in by.values() if len({level(x) for x in g}) == 1]
    print(f"logged groups: {len(by)}; all samples chose the same level: {len(same)}")
    n_inflated = 0
    for g in same:
        rs = [x["reward"] for x in g]
        sd = st.stdev(rs)
        if sd > 0:  # the only difference is the 0.03-per-question cost, but GRPO divides by the std
            n_inflated += 1
            print(
                f"  rewards {[round(x, 2) for x in rs]} -> advantages {[round((x - st.mean(rs)) / (sd + 1e-4), 1) for x in rs]}"
            )
    print(f"groups whose advantage comes only from question count: {n_inflated}")


def paired_dev(run: Path, boots: int = 20000) -> None:
    base = {e["case"]: e["reward"] for e in json.loads((run / "eval-base.json").read_text())["episodes"]}
    tuned = {e["case"]: e["reward"] for e in json.loads((run / "eval-grpo.json").read_text())["episodes"]}
    cond: dict[str, list[float]] = defaultdict(list)
    for c in base:
        cond[re.sub(r"-\d+$", "", c)].append(tuned[c] - base[c])
    flat = [x for v in cond.values() for x in v]
    print(
        f"dev: {len(flat)} cases from {len(cond)} conditions; paired diff (tuned - base) {st.mean(flat):.3f}"
    )
    rng = random.Random(0)
    keys = list(cond)
    means = sorted(st.mean(x for k in rng.choices(keys, k=len(keys)) for x in cond[k]) for _ in range(boots))
    print(
        f"condition-level bootstrap 95% CI [{means[int(0.025 * boots)]:.2f}, {means[int(0.975 * boots)]:.2f}]; P(diff>=0)={sum(m >= 0 for m in means) / boots:.2f}"
    )
    print({k: round(st.mean(v), 2) for k, v in sorted(cond.items(), key=lambda kv: st.mean(kv[1]))})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    run = ap.parse_args().run
    training_curve(run)
    tie_groups(run)
    paired_dev(run)


if __name__ == "__main__":
    main()
