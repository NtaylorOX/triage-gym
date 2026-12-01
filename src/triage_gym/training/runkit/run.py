"""The run folder: one folder per run, pushed to a private Hugging Face repo so no session loss costs work.

`runs/<run_id>/` holds adapters, checkpoints, eval files, logs and the MLflow database. `backup(tag)`
uploads it to
`<hf_prefix>/<run_id>/` in the repo (not raising unless strict). `resume()` downloads that folder again.
Each stage
(SFT, GRPO, eval) is its own process and finds the run through `--run-id` or the `RUN_ID` file in
`runs/latest`.
"""

from __future__ import annotations

import glob
import json
import os
import shutil
import sqlite3
import time
from pathlib import Path
from typing import Any, Protocol

from triage_gym.training.runkit.config import RunConfig, new_run_id

BACKUP_IGNORE = ["mlflow.db", "mlflow.db-*", "mlflow-snapshot.db"]


class HubLike(Protocol):
    def create_repo(self, repo_id: str, **kw: Any) -> object: ...
    def upload_file(self, **kw: Any) -> object: ...
    def upload_folder(self, **kw: Any) -> object: ...


def last_checkpoint(folder: str | Path) -> str | None:
    """Newest `checkpoint-<step>` folder inside `folder`, or None."""
    cks = [
        d for d in glob.glob(f"{folder}/checkpoint-*") if os.path.isdir(d) and d.rsplit("-", 1)[-1].isdigit()
    ]
    return max(cks, key=lambda d: int(d.rsplit("-", 1)[-1])) if cks else None


class Run:
    def __init__(
        self, cfg: RunConfig, run_id: str, *, smoke: bool = False, hub: HubLike | None = None
    ) -> None:
        self.cfg, self.run_id, self.smoke = cfg, run_id, smoke
        self.out = Path(cfg.runs_dir) / run_id
        self.out.mkdir(parents=True, exist_ok=True)
        self.prefix = f"{cfg.hf_prefix}/{run_id}"
        self.hub = hub
        self.session_start()

    @classmethod
    def open(
        cls, cfg: RunConfig, run_id: str | None, *, smoke: bool = False, hub: HubLike | None = None
    ) -> Run:
        """A new run (no `run_id`; it becomes `runs/latest`) or an existing one (`run_id`, or "latest")."""
        runs = Path(cfg.runs_dir)
        runs.mkdir(parents=True, exist_ok=True)
        latest = runs / "LATEST"
        if run_id == "latest-or-new":
            run_id = "latest" if latest.exists() else None
        if run_id == "latest":
            if not latest.exists():
                raise SystemExit(f"no earlier run: {latest} is missing")
            run_id = latest.read_text().strip()
        elif run_id is None:
            run_id = new_run_id()
        latest.write_text(run_id)
        if hub is None and cfg.hf_repo and os.environ.get("HF_TOKEN"):
            from huggingface_hub import HfApi

            hub = HfApi(token=os.environ["HF_TOKEN"])  # type: ignore[assignment]
        return cls(cfg, run_id, smoke=smoke, hub=hub)

    @property
    def backing_up(self) -> bool:
        return self.hub is not None and self.cfg.hf_repo is not None

    def check_backup(self) -> None:
        """Fail now, not after an hour, if the token cannot write. A smoke run may go without a backup."""
        if self.backing_up:
            assert self.hub is not None and self.cfg.hf_repo is not None
            self.hub.create_repo(self.cfg.hf_repo, repo_type="model", private=True, exist_ok=True)
        elif self.cfg.hf_repo and not self.smoke:
            raise SystemExit(
                "No HF_TOKEN, so nothing would be backed up. Set the HF_TOKEN secret (write access), "
                "or set hf_repo=null to run without a backup."
            )
        else:
            print("WARNING: no backup to Hugging Face for this run", flush=True)

    def backup(self, tag: str, strict: bool = False) -> bool:
        """Push the run folder to the private HF repo. Never raises unless `strict`."""
        if not self.backing_up:
            return False
        assert self.hub is not None and self.cfg.hf_repo is not None
        repo = self.cfg.hf_repo
        try:
            info = {"run_id": self.run_id, "last_backup": tag, "time": time.strftime("%Y-%m-%d %H:%M:%S")}
            (self.out / "RUN_INFO.json").write_text(json.dumps(info))
            db = self.out / "mlflow.db"
            if db.exists():  # copy the live database safely; a plain file copy can catch it mid-write
                src, dst = sqlite3.connect(db), sqlite3.connect(self.out / "mlflow-snapshot.db")
                src.backup(dst)
                src.close()
                dst.close()
                self.hub.upload_file(
                    path_or_fileobj=str(self.out / "mlflow-snapshot.db"),
                    path_in_repo=f"{self.prefix}/mlflow.db",
                    repo_id=repo,
                    repo_type="model",
                )
            self.hub.upload_folder(
                folder_path=str(self.out),
                path_in_repo=self.prefix,
                repo_id=repo,
                repo_type="model",
                ignore_patterns=BACKUP_IGNORE,
                commit_message=f"{self.run_id}: {tag}",
            )
            print(f"[backup] {tag} -> hf.co/{repo}/tree/main/{self.prefix}", flush=True)
            return True
        except Exception as e:
            if strict:
                raise
            print(
                f"[backup] WARNING: {tag} failed ({type(e).__name__}: {e}); retrying at the next backup",
                flush=True,
            )
            return False

    def resume(self) -> None:
        """Download this run's folder from the repo (after a crash, a timeout or on another machine)."""
        if not self.backing_up or not self.cfg.hf_repo:
            raise SystemExit("resuming needs HF_TOKEN and hf_repo")
        from huggingface_hub import snapshot_download

        tmp = Path(self.cfg.runs_dir) / ".hf-resume"
        snapshot_download(
            self.cfg.hf_repo,
            repo_type="model",
            allow_patterns=[f"{self.prefix}/*"],
            local_dir=str(tmp),
            token=os.environ["HF_TOKEN"],
        )
        shutil.copytree(tmp / self.prefix, self.out, dirs_exist_ok=True)
        print(
            f"resumed {self.run_id} | finished SFT adapter: {(self.out / 'sft' / 'best' / 'DONE').exists()}"
            f" | last SFT checkpoint folder: {last_checkpoint(self.out / 'sft')}"
            f" | GRPO checkpoint: {last_checkpoint(self.out / 'grpo')}",
            flush=True,
        )

    # Time budget. Kaggle kills a session at 12 h, so the clock is the session's: the file is
    # on the session's own disk (a new session, e.g. after a resume, starts a new clock). Delete it to reset.
    def _clock_file(self) -> Path:
        return Path(self.cfg.runs_dir) / "SESSION_START"

    def session_start(self) -> float:
        f = self._clock_file()
        if not f.exists():
            f.write_text(str(time.time()))
        return float(f.read_text())

    def budget_left(self) -> float:
        """Seconds of the time budget not yet used in this session."""
        return self.cfg.time_budget_h * 3600 - (time.time() - self.session_start())


def time_budget_callback(run: Run) -> Any:
    from transformers import TrainerCallback

    class TimeBudget(TrainerCallback):  # type: ignore[misc]
        def on_step_end(self, args: Any, state: Any, control: Any, **kw: Any) -> Any:
            if run.budget_left() < 0:
                print(
                    f"[budget] {run.cfg.time_budget_h} h used at step {state.global_step}: stopping",
                    flush=True,
                )
                control.should_training_stop = True
            return control

    return TimeBudget()
