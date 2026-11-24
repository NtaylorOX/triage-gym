"""Stage 2: GRPO against the simulated patient.  python scripts/grpo.py --config configs/run-kaggle-t4x2.yaml
[--smoke]"""

import sys

from triage_gym.training.runkit import cli


def main() -> int:
    from triage_gym.training.runkit import grpo_stage

    return cli.stage(__doc__ or "", grpo_stage.main)


if __name__ == "__main__":
    sys.exit(main())
