"""Write a Kaggle script kernel that carries this checkout inside run.py (no GitHub token, no secrets).

    python -m triage_gym.gpu.kaggle_bundle OUT_DIR --owner niallkrebstaylor --slug triage-grpo-smoke \\
        --phases setup,preflight,train,eval --config configs/kaggle-grpo-smoke.yaml
    kaggle kernels push -p OUT_DIR --accelerator NvidiaTeslaT4 -t 28800

Ships src/, pyproject.toml, README.md, cases/train-v5, cases/dev-v5 and configs/ as repo.zip in a private
Kaggle dataset (run.py itself is capped near 1 MB). Never held-out.
"""

from __future__ import annotations

import argparse
import io
import json
import zipfile
from pathlib import Path

INCLUDE = ["src", "cases/train-v5", "cases/dev-v5", "configs", "pyproject.toml", "README.md"]
SCRIPT = """\
import glob, os, sys, zipfile
os.makedirs("/kaggle/working/repo", exist_ok=True)
found = glob.glob("/kaggle/input/**/repo.zip", recursive=True)
print("repo.zip:", found, flush=True)
zipfile.ZipFile(found[0]).extractall("/kaggle/working/repo")
os.environ.update({env!r})
sys.path.insert(0, "/kaggle/working/repo/src")
from triage_gym.gpu.kaggle_run import main
raise SystemExit(main())
"""


def build(root: Path) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for item in INCLUDE:
            for p in sorted((root / item).rglob("*") if (root / item).is_dir() else [root / item]):
                if p.is_file() and "__pycache__" not in p.parts:
                    z.write(p, p.relative_to(root))
    return buf.getvalue()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--owner", required=True)
    ap.add_argument("--slug", required=True)
    ap.add_argument("--phases", default="setup,preflight,train,eval")
    ap.add_argument("--config", default="configs/kaggle-grpo-qwen3-1p7b.yaml")
    ap.add_argument("--n-eval", default="80")
    ap.add_argument("--dataset", default="triage-gym-code")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    env = {"TRIAGE_PHASES": a.phases, "TRIAGE_CONFIG": a.config, "TRIAGE_N_EVAL": a.n_eval}
    (a.out / "run.py").write_text(SCRIPT.format(env=env))
    data = a.out / "dataset"
    data.mkdir(exist_ok=True)
    (data / "repo.zip").write_bytes(build(Path.cwd()))
    (data / "dataset-metadata.json").write_text(
        json.dumps({"title": a.dataset, "id": f"{a.owner}/{a.dataset}", "licenses": [{"name": "other"}]})
    )
    meta = {
        "id": f"{a.owner}/{a.slug}",
        "title": a.slug,
        "code_file": "run.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "dataset_sources": [f"{a.owner}/{a.dataset}"],
    }
    (a.out / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
