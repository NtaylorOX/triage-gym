"""Stage 1: LoRA SFT warm-start.   python scripts/sft.py --config configs/run-kaggle-t4x2.yaml [--smoke]"""

import sys

from triage_gym.training.runkit import cli


def main() -> int:
    from triage_gym.training.runkit import sft_stage

    return cli.stage(__doc__ or "", sft_stage.main, new_run=True)


if __name__ == "__main__":
    sys.exit(main())
