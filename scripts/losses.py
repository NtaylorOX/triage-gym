"""Print (and plot, if matplotlib is installed) the SFT train and eval loss of a run folder.

    python scripts/losses.py runs/<run-id>            # a restored or local run folder
    python scripts/losses.py --hf <run-id>            # read the backup on the Hub instead (needs HF_TOKEN)

The numbers come from `trainer_state.json` in the newest `sft/checkpoint-*`; the plot is saved as
`sft-loss.png` next to the run's `sft` folder.
"""

import argparse
import json
import re
import sys
from pathlib import Path

HF_REPO = "NTaylor/triage-gym-checkpoints"


def newest_state(run: Path) -> Path:
    states = sorted(
        run.glob("sft/checkpoint-*/trainer_state.json"),
        key=lambda p: int(re.search(r"checkpoint-(\d+)", str(p)).group(1)),  # type: ignore[union-attr]
    )
    if not states:
        sys.exit(f"no sft/checkpoint-*/trainer_state.json under {run}")
    return states[-1]


def fetch_from_hub(run_id: str) -> Path:
    from huggingface_hub import hf_hub_download, list_repo_files

    prefix = f"kaggle-runs/{run_id}/sft/"
    files = [f for f in list_repo_files(HF_REPO) if f.startswith(prefix) and f.endswith("trainer_state.json")]
    if not files:
        sys.exit(f"no trainer_state.json under {prefix} in {HF_REPO}")
    newest = max(files, key=lambda f: int(re.search(r"checkpoint-(\d+)", f).group(1)))  # type: ignore[union-attr]
    return Path(hf_hub_download(HF_REPO, newest))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", help="run folder, or a run id with --hf")
    ap.add_argument("--hf", action="store_true")
    a = ap.parse_args()
    state = fetch_from_hub(a.run) if a.hf else newest_state(Path(a.run))
    log = json.loads(state.read_text())["log_history"]
    train = [(r["step"], r["loss"]) for r in log if "loss" in r]
    ev = [(r["step"], r["eval_loss"]) for r in log if "eval_loss" in r]
    print(f"from {state}")
    print("step  train_loss  eval_loss")
    train_by, ev_by = dict(train), dict(ev)
    for step in sorted(train_by.keys() | ev_by.keys()):
        t = f"{train_by[step]:.4f}" if step in train_by else ""
        e = f"{ev_by[step]:.4f}" if step in ev_by else ""
        print(f"{step:>4}  {t:>10}  {e}")
    try:
        import matplotlib  # type: ignore[import-not-found,unused-ignore]

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # type: ignore[import-not-found,unused-ignore]
    except ImportError:
        return 0
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot(*zip(*train, strict=True), label="train")
    if ev:
        ax.plot(*zip(*ev, strict=True), marker="o", label="eval")
    ax.set_xlabel("step")
    ax.set_ylabel("loss")
    ax.legend()
    out = Path("sft-loss.png") if a.hf else Path(a.run) / "sft-loss.png"
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    print("plot saved to", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
