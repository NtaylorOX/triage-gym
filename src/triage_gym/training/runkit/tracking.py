"""MLflow tracking shared by the stages of a run: one parent run, found again by id in each new process.

Local sqlite database in the run folder by default (it is backed up with the run); set `MLFLOW_TRACKING_URI`
(a Kaggle secret, or an environment variable) to log live to a server instead.
"""

from __future__ import annotations

import os
from typing import Any

from triage_gym.training.runkit.run import Run

EXPERIMENT = "triage-grpo"


def start(run: Run, params: dict[str, Any]) -> bool:
    """Start (or rejoin) this run's MLflow run. Returns True when tracking is on."""
    if run.cfg.tracker != "mlflow":
        return False
    import mlflow

    uri = os.environ.get("MLFLOW_TRACKING_URI") or f"sqlite:///{(run.out / 'mlflow.db').resolve()}"
    mlflow.set_tracking_uri(uri)
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        mlflow.create_experiment(EXPERIMENT, artifact_location=str((run.out / "mlartifacts").resolve()))
    mlflow.set_experiment(EXPERIMENT)
    id_file = run.out / "mlflow_run_id"
    if id_file.exists():
        mlflow.start_run(run_id=id_file.read_text().strip())
    else:
        active = mlflow.start_run(run_name=f"triage-{run.run_id}")
        id_file.write_text(active.info.run_id)
        mlflow.log_params(params)
    print("MLflow tracking to:", uri, flush=True)
    os.environ["MLFLOW_TRACKING_URI"] = uri  # so the HF Trainer's MLflow callback logs to the same place
    return True


def end(status: str = "FINISHED") -> None:
    try:
        import mlflow

        if mlflow.active_run():
            mlflow.end_run(status)
    except Exception:
        pass
