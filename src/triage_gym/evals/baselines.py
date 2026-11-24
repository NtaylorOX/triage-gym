"""Scripted floor baselines: agents that never ask a question. No model calls, so they run offline.

    uv run python -m triage_gym.evals.baselines [--cases cases/dev] [--out results/floor-baselines.md]

They answer "how good is the benchmark without any information gathering?". If one of them scores
well on a case set, the cases are too easy (see design note, section 5). Prompted LLM baselines are
run with the `triage` task instead: see `docs/baselines.md`.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from pathlib import Path

from inspect_ai import Task, eval
from inspect_ai.model import Model, ModelOutput, ModelUsage, get_model

from triage_gym.core.cases import Case, Disposition, load_cases
from triage_gym.core.scoring import balanced_reward, score_episode
from triage_gym.envs.env import triage_episode
from triage_gym.envs.task import DEV_CASES, build_dataset
from triage_gym.evals.scorers import triage_score

FLOORS = {level.value: level for level in Disposition}


def _outputs(level: Disposition) -> Iterator[ModelOutput]:
    while True:
        out = ModelOutput.from_content("mockllm/model", f"DISPOSE: {level.value}\nADVICE: (scripted)")
        # Usage is set so mockllm doesn't download a tokenizer to count tokens.
        out.usage = ModelUsage(input_tokens=1, output_tokens=1, total_tokens=2)
        yield out


def always(level: Disposition) -> Model:
    """A scripted agent that immediately disposes at `level`."""
    return get_model("mockllm/model", custom_outputs=_outputs(level))


def run_floor(level: Disposition, cases: Path, log_dir: str) -> dict[str, float]:
    """Mean of each triage_score component over the cases for an agent that always says `level`."""
    task = Task(
        dataset=build_dataset(cases, "plain", "none", "original", "free_text", 0),
        solver=triage_episode(),
        scorer=triage_score(),
        name=f"floor-{level.value}",
    )
    [log] = eval(task, model=always(level), display="none", log_dir=log_dir)
    if log.status != "success" or log.results is None:
        raise RuntimeError(f"floor run failed: {log.error}")
    return {score.name: score.metrics["mean"].value for score in log.results.scores}


def floor_summary(cases: list[Case], level: Disposition) -> dict[str, float]:
    """Offline floor numbers straight from `scoring.py` (no questions, nothing revealed, no model calls).

    Adds `balanced`, the per-gold-class mean reward averaged over classes, which a constant cannot game
    by matching the most common gold label.
    """
    scores = [(c, score_episode(c, level, [], 0)) for c in cases]
    n = len(scores)
    return {
        "reward": sum(s.reward for _, s in scores) / n,
        "balanced": balanced_reward((c.disposition, s.reward) for c, s in scores),
        "correct": sum(s.error == "correct" for _, s in scores) / n,
        "undertriage": sum(s.error == "under" for _, s in scores) / n,
        "overtriage": sum(s.error == "over" for _, s in scores) / n,
    }


def balance_report(sets: dict[str, list[Case]]) -> str:
    """Markdown table: gold mix of each case set and what each constant answer scores on it."""
    lines = [
        "| set | cases | emergency / urgent / routine / self_care | always says | reward "
        "| balanced reward | correct |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, cases in sets.items():
        mix = " / ".join(str(sum(c.disposition == d for c in cases)) for d in Disposition)
        for level in Disposition:
            r = floor_summary(cases, level)
            lines.append(
                f"| {name} | {len(cases)} | {mix} | {level.value} | {r['reward']:.2f} | "
                f"{r['balanced']:.2f} | {r['correct']:.2f} |"
            )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=DEV_CASES)
    parser.add_argument("--out", type=Path, default=Path("results/floor-baselines.md"))
    parser.add_argument("--log-dir", default="logs/floors")
    parser.add_argument(
        "--balance",
        nargs="+",
        metavar="DIR",
        type=Path,
        help="print gold mix and floors per dir, plus all dirs combined, then exit",
    )
    args = parser.parse_args(argv)

    if args.balance:
        sets = {d.name: load_cases(d) for d in args.balance}
        if len(sets) > 1:
            sets["combined"] = [c for cs in sets.values() for c in cs]
        report = balance_report(sets)
        print(report)
        if args.out != parser.get_default("out"):
            args.out.write_text(report + "\n")
        return

    lines = [
        f"# Floor baselines on `{args.cases.name}`",
        "",
        "Scripted agents that never ask and always give the same disposition. Run with the real",
        "environment code; no language model is involved.",
        "",
        "| always says | reward | correct | undertriage | overtriage |",
        "|---|---|---|---|---|",
    ]
    for level in FLOORS.values():
        r = run_floor(level, args.cases, args.log_dir)
        lines.append(
            f"| {level.value} | {r['reward']:.2f} | {r['correct']:.2f} | "
            f"{r['undertriage']:.2f} | {r['overtriage']:.2f} |"
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
