"""Shared entry point for the `scripts/*.py` stage scripts: parse the common arguments, set up the process,
run a stage."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

from triage_gym.training.runkit import env, servers
from triage_gym.training.runkit.config import RunConfig, load_config
from triage_gym.training.runkit.run import Run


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
