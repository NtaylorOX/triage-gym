"""Shared entry point for the `scripts/*.py` stage scripts: parse the common arguments, set up the process,
run a stage."""

from __future__ import annotations

import argparse
import importlib
import subprocess
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

from triage_gym.training.runkit import env, servers
from triage_gym.training.runkit.config import RunConfig, load_config
from triage_gym.training.runkit.run import Run

# stage name -> (module in runkit, whether it starts a new run)
STAGES = {"sft": ("sft_stage", True), "grpo": ("grpo_stage", False), "eval": ("eval_stage", False)}


def parser(description: str) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--config", type=Path, help="YAML run config (see configs/run-*.yaml)")
    ap.add_argument(
        "--run-id",
        help="the run to continue (a timestamp); default: the latest run (sft.py starts a new one)",
    )
    ap.add_argument("--resume", action="store_true", help="download the run folder from the HF repo first")
    ap.add_argument("--smoke", action="store_true", help="a few steps to check that everything runs")
    ap.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override a config value",
    )
    return ap


def stage(
    description: str, fn: Callable[[Run], object], argv: Sequence[str] | None = None, *, new_run: bool = False
) -> int:
    """Run one stage. Imports of torch happen inside `fn`, after `setup_process` has pinned the GPU."""
    a = parser(description).parse_args(argv)
    cfg = load_config(a.config, a.overrides, a.smoke)
    env.setup_process(cfg)
    run = Run.open(cfg, a.run_id or (None if new_run else "latest-or-new"), smoke=a.smoke)
    print(f"run {run.run_id} -> {run.out}", flush=True)
    if a.resume:
        run.resume()
    run.check_backup()
    fn(run)
    return 0


def run_stage(name: str, description: str, argv: Sequence[str] | None = None) -> int:
    """One stage by name (`sft`, `grpo`, `eval`); torch is imported only inside the stage module."""
    module, new_run = STAGES[name]
    fn = importlib.import_module(f"triage_gym.training.runkit.{module}").main
    return stage(description, fn, argv, new_run=new_run)


def pipeline(description: str, launch: Callable[[str], list[str]], argv: Sequence[str] | None = None) -> int:
    """All stages of a run, each its own process (`launch(name)` is the command that runs one stage).

    Finished stages are skipped on a rerun (SFT leaves `sft/best/DONE`), so this is also how a run resumes.
    """
    a = parser(description).parse_args(argv)
    cfg = load_config(a.config, a.overrides, a.smoke)
    env.load_secrets()
    run = Run.open(cfg, a.run_id, smoke=a.smoke)  # a new run id unless one was given
    common = [
        "--run-id",
        run.run_id,
        *(["--config", str(a.config)] if a.config else []),
        *(["--smoke"] if a.smoke else []),
    ]
    for o in a.overrides:
        common += ["--set", o]
    print("pipeline run", run.run_id, flush=True)
    if a.resume:
        run.resume()
    stages = (["sft"] if cfg.sft else []) + ["grpo", "eval"]
    try:
        for s in stages:
            subprocess.run([*launch(s), *common], check=True)
    finally:
        servers.stop(servers.folder(cfg))
    return 0


def serve(argv: Sequence[str] | None = None) -> int:
    ap = parser("Start or stop the vLLM servers (patient simulator, dev-eval policy) on this machine.")
    ap.add_argument("action", choices=["start", "stop"])
    ap.add_argument("--roles", default="sim,policy", help="comma list from: sim, policy")
    ap.add_argument(
        "--host", default="127.0.0.1", help="use 0.0.0.0 to serve another machine (also set sim_url there)"
    )
    a = ap.parse_args(argv)
    cfg: RunConfig = load_config(a.config, a.overrides, a.smoke)
    env.load_secrets()
    folder = servers.folder(cfg)
    if a.action == "stop":
        servers.stop(folder)
    else:
        servers.start(cfg, a.roles.split(","), folder, a.host)
    return 0


if __name__ == "__main__":
    sys.exit(serve())
