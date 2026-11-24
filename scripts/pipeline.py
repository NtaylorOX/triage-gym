"""Everything in one go: servers, SFT, GRPO, final evaluation, each stage its own process.

    python scripts/pipeline.py --config configs/run-kaggle-t4x2.yaml [--smoke] [--run-id <timestamp> --resume]

Stages that finished are skipped on a rerun (SFT leaves `sft/best/DONE`), so this is also how a run is
resumed.
"""

import subprocess
import sys
from pathlib import Path

from triage_gym.training.runkit import cli, env, servers
from triage_gym.training.runkit.config import load_config
from triage_gym.training.runkit.run import Run

HERE = Path(__file__).resolve().parent


def main() -> int:
    a = cli.parser(__doc__ or "").parse_args()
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
    stages = (["sft.py"] if cfg.sft else []) + ["grpo.py", "eval.py"]
    try:
        for s in stages:
            subprocess.run([sys.executable, str(HERE / s), *common], check=True)
    finally:
        servers.stop(servers.folder(cfg))
    return 0


if __name__ == "__main__":
    sys.exit(main())
