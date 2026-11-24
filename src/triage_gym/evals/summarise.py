"""Summarise Inspect logs of the triage task as a markdown table (mean and standard error per metric).

uv run python -m triage_gym.evals.summarise name=logs/dir [name=logs/dir ...] [--out results/x.md]
"""

from __future__ import annotations

import argparse
import statistics
from pathlib import Path

from inspect_ai.log import read_eval_log

from triage_gym.core.cases import Case, Disposition
from triage_gym.core.scoring import balanced_reward, score_episode

COLUMNS = [
    "reward",
    "correct",
    "undertriage",
    "overtriage",
    "red_flag_recall",
    "n_questions",
    "no_disposition",
    "balanced_reward",
]


def summarise_log(path: str) -> dict[str, tuple[float, float]]:
    log = read_eval_log(path)
    if log.results is None:
        raise ValueError(f"{path}: no results (status {log.status})")
    out: dict[str, tuple[float, float]] = {}
    for score in log.results.scores:
        for name, metric in score.metrics.items():
            if name == "mean":
                out[score.name] = (metric.value, score.metrics["stderr"].value)
    return out


def rescore_log(path: str) -> dict[str, tuple[float, float]]:
    """Recompute the scores from the episodes in the log with the current `scoring.py` (no model calls)."""
    values: dict[str, list[float]] = {c: [] for c in COLUMNS if c != "balanced_reward"}
    by_gold: list[tuple[Disposition, float]] = []
    for sample in read_eval_log(path).samples or []:
        ep = sample.metadata["episode"]
        predicted = Disposition(ep["disposition"]) if ep["disposition"] else None
        case = Case.model_validate(sample.metadata["case"])
        s = score_episode(case, predicted, ep["revealed"], ep["n_questions"])
        by_gold.append((case.disposition, s.reward))
        row = {
            "reward": s.reward,
            "correct": float(s.error == "correct"),
            "undertriage": float(s.error == "under"),
            "overtriage": float(s.error == "over"),
            "red_flag_recall": s.red_flag_recall,
            "n_questions": float(s.n_questions),
            "no_disposition": float(s.error == "none"),
        }
        for c in values:
            values[c].append(row[c])
    out = {c: (statistics.mean(v), statistics.stdev(v) / len(v) ** 0.5) for c, v in values.items()}
    out["balanced_reward"] = (balanced_reward(by_gold), float("nan"))  # no simple standard error
    return out


def _cell(value: tuple[float, float]) -> str:
    mean, se = value
    return f"{mean:.2f}" if se != se else f"{mean:.2f} ({se:.2f})"  # NaN se: no standard error


def table(rows: dict[str, dict[str, tuple[float, float]]]) -> str:
    lines = ["| agent | " + " | ".join(COLUMNS) + " |", "|---|" + "---|" * len(COLUMNS)]
    for name, m in rows.items():
        cells = [_cell(m[c]) if c in m else "n/a" for c in COLUMNS]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("runs", nargs="+", help="name=log_dir; the newest .eval file in the directory is used")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--rescore", action="store_true", help="recompute rewards with the current scoring.py")
    args = ap.parse_args(argv)
    rows = {}
    for spec in args.runs:
        name, _, folder = spec.partition("=")
        newest = max(Path(folder).glob("*.eval"), key=lambda p: p.stat().st_mtime)
        rows[name] = (rescore_log if args.rescore else summarise_log)(str(newest))
    text = table(rows)
    print(text)
    if args.out:
        args.out.write_text(text + "\n")


if __name__ == "__main__":
    main()
