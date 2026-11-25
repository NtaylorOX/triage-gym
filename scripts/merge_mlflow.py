"""Copy the runs of several run folders' MLflow databases into one database, so they can be browsed together.

    uv run --with "mlflow>=3.18" python scripts/merge_mlflow.py runs-hf/kaggle-runs/*/mlflow.db \\
        --out runs-hf/combined-mlflow.db
    uv run --with "mlflow>=3.18" mlflow ui --backend-store-uri sqlite:///runs-hf/combined-mlflow.db

The databases come from Kaggle's newest MLflow; an older local MLflow refuses them as "out-of-date schema",
hence `--with "mlflow>=3.18"`.

Every run keeps its name, parameters, tags, metric histories and nesting (`sft` stays under its parent).
Each copy gets the tags `source_run` (the run folder name, from the database's parent folder) and
`source_run_id` (its id in the source database). Safe to rerun: a run already copied is skipped.
Artifacts (the eval JSON files) are not copied; they stay with the run folder.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

EXPERIMENT = "triage-grpo"
BATCH = 900  # MLflow accepts at most 1000 metrics per call
SKIP_TAGS = {"mlflow.parentRunId", "mlflow.user", "mlflow.source.name", "mlflow.source.type"}


def copied_ids(client: Any, exp_id: str) -> dict[str, str]:
    """source_run_id -> id of its copy in the combined database."""
    out: dict[str, str] = {}
    for r in client.search_runs([exp_id], max_results=50000):
        if "source_run_id" in r.data.tags:
            out[r.data.tags["source_run_id"]] = r.info.run_id
    return out


def merge(sources: list[Path], out: Path) -> tuple[int, int]:
    """Returns (runs copied, runs skipped)."""
    from mlflow.entities import Metric, Param, RunTag
    from mlflow.tracking import MlflowClient

    dest = MlflowClient(tracking_uri=f"sqlite:///{out.resolve()}")
    exp = dest.get_experiment_by_name(EXPERIMENT)
    exp_id = exp.experiment_id if exp else dest.create_experiment(EXPERIMENT)
    done = copied_ids(dest, exp_id)
    copied = skipped = 0
    for db in sources:
        src = MlflowClient(tracking_uri=f"sqlite:///{db.resolve()}")
        folder = db.resolve().parent.name
        src_exp = src.get_experiment_by_name(EXPERIMENT)
        if src_exp is None:
            print(f"{db}: no experiment {EXPERIMENT!r}, skipped")
            continue
        runs = sorted(
            src.search_runs([src_exp.experiment_id], max_results=50000), key=lambda r: r.info.start_time
        )
        new_ids: dict[str, str] = {}
        for r in runs:  # parents first (started earlier), so a child can point at its parent's copy
            sid = r.info.run_id
            if sid in done:
                new_ids[sid] = done[sid]
                skipped += 1
                continue
            tags = {k: v for k, v in r.data.tags.items() if k not in SKIP_TAGS}
            parent = r.data.tags.get("mlflow.parentRunId")
            if parent and parent in new_ids:
                tags["mlflow.parentRunId"] = new_ids[parent]
            tags["source_run"], tags["source_run_id"] = folder, sid
            new = dest.create_run(exp_id, start_time=r.info.start_time, tags=tags)
            nid = new.info.run_id
            metrics = [
                Metric(k, m.value, m.timestamp, m.step)
                for k in r.data.metrics
                for m in src.get_metric_history(sid, k)
            ]
            params = [Param(k, v) for k, v in r.data.params.items()]
            dest.log_batch(nid, params=params)
            for i in range(0, len(metrics), BATCH):
                dest.log_batch(nid, metrics=metrics[i : i + BATCH])
            dest.log_batch(nid, tags=[RunTag("source_status", r.info.status)])
            dest.set_terminated(
                nid, "FINISHED" if r.info.status == "RUNNING" else r.info.status, r.info.end_time
            )
            new_ids[sid] = nid
            copied += 1
        print(f"{db}: {len(runs)} runs")
    return copied, skipped


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("databases", nargs="+", type=Path, help="mlflow.db files, one per run folder")
    ap.add_argument("--out", type=Path, default=Path("combined-mlflow.db"))
    a = ap.parse_args()
    missing = [d for d in a.databases if not d.is_file()]
    if missing:
        sys.exit(f"not found: {', '.join(map(str, missing))}")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    copied, skipped = merge(a.databases, a.out)
    print(f"copied {copied} runs, skipped {skipped} already there -> {a.out}")
    print(f"view with: mlflow ui --backend-store-uri sqlite:///{a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
