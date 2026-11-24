"""Stage 3: base vs SFT vs SFT+GRPO on dev cases.  python scripts/eval.py --config configs/run-
kaggle-t4x2.yaml [--smoke]"""

import sys

from triage_gym.training.runkit import cli


def main() -> int:
    from triage_gym.training.runkit import eval_stage

    return cli.stage(__doc__ or "", eval_stage.main)


if __name__ == "__main__":
    sys.exit(main())
