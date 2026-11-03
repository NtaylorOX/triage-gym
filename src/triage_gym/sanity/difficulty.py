"""Keep the train problems a policy sometimes solves and sometimes misses, from logs of several samples each.

    uv run python -m triage_gym.sanity.difficulty logs/train-auto/*.eval --out data/mixed.json

All-right and all-wrong problems give GRPO groups with zero reward variance, so no gradient (half of all
groups in the first GRPO run). The output is a JSON list of problem ids for `problems_file` in the GRPO config.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from collections.abc import Iterable, Sequence
from pathlib import Path


def mixed_ids(paths: Iterable[str], lo: float = 0.2, hi: float = 0.8) -> list[str]:
    from inspect_ai.log import read_eval_log

    scores: dict[str, list[float]] = defaultdict(list)
    for path in paths:
        for s in read_eval_log(path).samples or []:
            sc = (s.scores or {}).get("gsm8k_score")
            if sc is not None:
                scores[str(s.id)].append(float(sc.value))  # type: ignore[arg-type]
    return sorted(i for i, v in scores.items() if len(v) > 1 and lo <= sum(v) / len(v) <= hi)


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--lo", type=float, default=0.2)
    ap.add_argument("--hi", type=float, default=0.8)
    args = ap.parse_args(argv)
    ids = mixed_ids(args.logs, args.lo, args.hi)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(ids))
    print(f"{len(ids)} mixed-pass-rate problems -> {args.out}")


if __name__ == "__main__":
    main()
