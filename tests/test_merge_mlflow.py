"""The MLflow merge script copies runs once, keeps nesting and metrics, and is safe to rerun."""

import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("mlflow")

SPEC = importlib.util.spec_from_file_location(
    "merge_mlflow", Path(__file__).resolve().parents[1] / "scripts" / "merge_mlflow.py"
)
assert SPEC and SPEC.loader
merge_mlflow = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(merge_mlflow)


def make_source(folder: Path) -> Path:
    import mlflow

    folder.mkdir(parents=True)
    db = folder / "mlflow.db"
    mlflow.set_tracking_uri(f"sqlite:///{db}")
    mlflow.create_experiment("triage-grpo")
    mlflow.set_experiment("triage-grpo")
    with mlflow.start_run(run_name="parent"):
        mlflow.log_params({"model": "m"})
        with mlflow.start_run(run_name="sft", nested=True):
            for step in range(3):
                mlflow.log_metric("loss", 1.0 / (step + 1), step=step)
    return db


def test_merge_copies_once_and_keeps_nesting(tmp_path: Path) -> None:
    from mlflow.tracking import MlflowClient

    a, b = make_source(tmp_path / "run-a"), make_source(tmp_path / "run-b")
    out = tmp_path / "combined.db"
    assert merge_mlflow.merge([a, b], out) == (4, 0)
    assert merge_mlflow.merge([a, b], out) == (0, 4)  # rerun copies nothing
    client = MlflowClient(tracking_uri=f"sqlite:///{out}")
    exp = client.get_experiment_by_name("triage-grpo")
    assert exp is not None
    runs = client.search_runs([exp.experiment_id])
    assert {r.data.tags["source_run"] for r in runs} == {"run-a", "run-b"}
    children = [r for r in runs if r.data.tags.get("mlflow.runName") == "sft"]
    assert len(children) == 2 and all("mlflow.parentRunId" in r.data.tags for r in children)
    assert all(len(client.get_metric_history(r.info.run_id, "loss")) == 3 for r in children)
