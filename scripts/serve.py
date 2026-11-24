"""Start or stop the vLLM servers.   python scripts/serve.py start --config configs/run-kaggle-t4x2.yaml"""

import sys

from triage_gym.training.runkit import cli

if __name__ == "__main__":
    sys.exit(cli.serve())
