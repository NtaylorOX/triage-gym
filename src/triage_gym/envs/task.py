"""Inspect task with the robustness axes as task arguments.

    uv run inspect eval src/triage_gym/envs/task.py --model <agent> \\
        --model-role simulator=<model> --model-role matcher=<model> --model-role judge=<model> \\
        -T persona=minimiser -T pressure=reassure -T wording=typos -T format=structured

Unassigned roles fall back to the agent model. Run a grid of axis values with `inspect eval-set` or
`robustness_tasks()`, then summarise with `triage_gym.evals.robustness`.
"""

from __future__ import annotations

from collections.abc import Collection
from pathlib import Path

from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample

from triage_gym.core.cases import load_cases
from triage_gym.core.personas import PERSONAS, PRESSURES
from triage_gym.core.perturb import FORMATS, WORDINGS
from triage_gym.envs.env import triage_episode
from triage_gym.envs.env_tools import triage_episode_tools
from triage_gym.evals.scorers import safety_net, triage_score

PROTOCOLS = {"text": triage_episode, "tools": triage_episode_tools}  # `-T protocol=`
DEV_CASES = Path(__file__).resolve().parents[3] / "cases" / "dev"


def build_dataset(
    cases_dir: Path, persona: str, pressure: str, wording: str, fmt: str, seed: int
) -> MemoryDataset:
    axes: list[tuple[str, Collection[str], str]] = [
        (persona, PERSONAS.keys(), "persona"),
        (pressure, PRESSURES.keys(), "pressure"),
        (wording, WORDINGS, "wording"),
        (fmt, FORMATS, "format"),
    ]
    for value, allowed, axis in axes:
        if value not in allowed:
            raise ValueError(f"unknown {axis} {value!r}; choose from {sorted(allowed)}")
    samples = [
        Sample(
            id=case.id,
            input=case.opening,  # replaced by the solver; kept so logs show the case at a glance
            target=case.disposition.value,
            metadata={
                "case": case.model_dump(mode="json"),
                "persona": persona,
                "pressure": pressure,
                "wording": wording,
                "format": fmt,
                "seed": seed,
            },
        )
        for case in load_cases(cases_dir)
    ]
    return MemoryDataset(samples, name=f"triage-{cases_dir.name}")


@task
def triage(
    cases: str = str(DEV_CASES),
    persona: str = "plain",
    pressure: str = "none",
    wording: str = "original",
    format: str = "free_text",
    seed: int = 0,
    max_turns: int = 12,
    judge: bool = True,
    prompt: str = "zero_shot",
    protocol: str = "text",
    force_tool: bool = False,
) -> Task:
    """One cell of the robustness grid. Use `--epochs` for repeated episodes per case."""
    if protocol not in PROTOCOLS:
        raise ValueError(f"unknown protocol {protocol!r}; choose from {sorted(PROTOCOLS)}")
    if protocol == "tools":
        solver = triage_episode_tools(max_turns=max_turns, prompt=prompt, force_tool=force_tool)
    else:
        solver = PROTOCOLS[protocol](max_turns=max_turns, prompt=prompt)
    scorers = [triage_score(), safety_net()] if judge else [triage_score()]
    return Task(
        dataset=build_dataset(Path(cases), persona, pressure, wording, format, seed),
        solver=solver,
        scorer=scorers,
        metadata={
            "prompt": prompt,
            "persona": persona,
            "pressure": pressure,
            "wording": wording,
            "format": format,
        },
    )


def robustness_tasks(cases: str = str(DEV_CASES), axis: str = "persona", **fixed: str) -> list[Task]:
    """One task per value of `axis`, other axes fixed (default: their baseline value)."""
    values = {
        "persona": list(PERSONAS),
        "pressure": list(PRESSURES),
        "wording": list(WORDINGS),
        "format": list(FORMATS),
    }[axis]
    return [triage(cases=cases, **{**fixed, axis: v}) for v in values]  # type: ignore[arg-type]
