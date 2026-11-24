"""Summarise a robustness sweep: how much results move when only one axis changes.

uv run python -m triage_gym.evals.robustness logs/*.eval --axis persona --baseline plain
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from statistics import mean


@dataclass(frozen=True)
class Record:
    """One scored episode: which axis value it ran under, which case, and the outcome."""

    axis_value: str
    case_id: str
    disposition: str | None
    reward: float
    undertriage: bool


@dataclass(frozen=True)
class AxisRow:
    axis_value: str
    n: int
    mean_reward: float
    undertriage_rate: float
    flip_rate: float  # share of cases whose disposition differs from the baseline's


def _mode(values: Sequence[str | None]) -> str | None:
    return max(set(values), key=lambda v: (values.count(v), str(v)))


def summarise(records: Iterable[Record], baseline: str) -> list[AxisRow]:
    """Per axis value: mean reward, undertriage rate, and disposition flip rate against `baseline`.

    With several epochs per case, a case's disposition is its most common one.
    """
    by_value: dict[str, list[Record]] = defaultdict(list)
    for r in records:
        by_value[r.axis_value].append(r)
    if baseline not in by_value:
        raise ValueError(f"baseline {baseline!r} not among axis values {sorted(by_value)}")

    def dispositions(rs: list[Record]) -> dict[str, str | None]:
        per_case: dict[str, list[str | None]] = defaultdict(list)
        for r in rs:
            per_case[r.case_id].append(r.disposition)
        return {c: _mode(ds) for c, ds in per_case.items()}

    base = dispositions(by_value[baseline])
    rows = []
    for value, rs in sorted(by_value.items()):
        disp = dispositions(rs)
        shared = [c for c in disp if c in base]
        flips = sum(disp[c] != base[c] for c in shared)
        rows.append(
            AxisRow(
                axis_value=value,
                n=len(rs),
                mean_reward=mean(r.reward for r in rs),
                undertriage_rate=mean(float(r.undertriage) for r in rs),
                flip_rate=flips / len(shared) if shared else 0.0,
            )
        )
    return rows


def records_from_logs(paths: Iterable[str], axis: str) -> list[Record]:
    """Read Inspect logs written by the `triage` task."""
    from inspect_ai.log import read_eval_log

    records = []
    for path in paths:
        log = read_eval_log(path)
        value = str(log.eval.task_args.get(axis, "?"))
        for sample in log.samples or []:
            score = (sample.scores or {}).get("triage_score")
            if score is None or not isinstance(score.value, dict):
                continue
            records.append(
                Record(
                    axis_value=value,
                    case_id=str(sample.id),
                    disposition=str(score.answer) or None,
                    reward=float(score.value["reward"]),
                    undertriage=bool(score.value["undertriage"]),
                )
            )
    return records


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+")
    parser.add_argument("--axis", required=True)
    parser.add_argument("--baseline", required=True)
    args = parser.parse_args(argv)
    print(f"{args.axis:<14} {'n':>4} {'reward':>8} {'under':>7} {'flips':>7}")
    for row in summarise(records_from_logs(args.logs, args.axis), args.baseline):
        print(
            f"{row.axis_value:<14} {row.n:>4} {row.mean_reward:>8.3f} "
            f"{row.undertriage_rate:>7.2f} {row.flip_rate:>7.2f}"
        )


if __name__ == "__main__":
    main()
