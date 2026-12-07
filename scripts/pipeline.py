"""Everything in one go: servers, SFT, GRPO, final evaluation, each stage its own process.

    python scripts/pipeline.py --config configs/run-kaggle-t4x2.yaml [--smoke] [--run-id <timestamp> --resume]

Stages that finished are skipped on a rerun (SFT leaves `sft/best/DONE`), so this is also how a run is
resumed.
"""

import sys
from pathlib import Path

from triage_gym.training.runkit import cli

HERE = Path(__file__).resolve().parent


def main() -> int:
    return cli.pipeline(__doc__ or "", lambda stage: [sys.executable, str(HERE / f"{stage}.py")])


if __name__ == "__main__":
    sys.exit(main())
