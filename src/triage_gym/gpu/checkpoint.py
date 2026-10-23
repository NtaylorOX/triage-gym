"""Checkpoints on the Hugging Face Hub, so a run started on one provider resumes on another.

Layout in the model repo: `runs/<run_id>/checkpoint-<step>/...` and TensorBoard logs in
`runs/<run_id>/logs/`. The newest step wins.
The training script calls `latest` on start and `push` after every save (Trainer `save_steps`).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Protocol

_STEP = re.compile(r"^runs/(?P<run>[^/]+)/checkpoint-(?P<step>\d+)/")


class HubLike(Protocol):
    def list_repo_files(self, repo_id: str) -> list[str]: ...
    def upload_folder(self, *, repo_id: str, folder_path: str, path_in_repo: str) -> object: ...
    def snapshot_download(self, *, repo_id: str, allow_patterns: str, local_dir: str) -> str: ...


def latest_step(files: list[str], run_id: str) -> int | None:
    steps = [int(m["step"]) for f in files if (m := _STEP.match(f)) and m["run"] == run_id]
    return max(steps) if steps else None


def push(hub: HubLike, repo_id: str, run_id: str, step: int, folder: Path) -> None:
    hub.upload_folder(
        repo_id=repo_id, folder_path=str(folder), path_in_repo=f"runs/{run_id}/checkpoint-{step}"
    )


def push_logs(hub: HubLike, repo_id: str, run_id: str, folder: Path) -> None:
    """Upload TensorBoard event files; the Hub's "Training metrics" tab renders `*tfevents*` files."""
    hub.upload_folder(repo_id=repo_id, folder_path=str(folder), path_in_repo=f"runs/{run_id}/logs")


def resume(hub: HubLike, repo_id: str, run_id: str, dest: Path) -> Path | None:
    """Download the newest checkpoint into `dest` and return its folder, or None for a fresh run."""
    step = latest_step(hub.list_repo_files(repo_id), run_id)
    if step is None:
        return None
    hub.snapshot_download(
        repo_id=repo_id, allow_patterns=f"runs/{run_id}/checkpoint-{step}/*", local_dir=str(dest)
    )
    return dest / "runs" / run_id / f"checkpoint-{step}"


class RealHub:
    """Thin wrapper over huggingface_hub; token is read from HF_TOKEN by the library."""

    def __init__(self) -> None:
        from huggingface_hub import HfApi

        self._api = HfApi()

    def list_repo_files(self, repo_id: str) -> list[str]:
        return list(self._api.list_repo_files(repo_id))

    def upload_folder(self, *, repo_id: str, folder_path: str, path_in_repo: str) -> object:
        return self._api.upload_folder(repo_id=repo_id, folder_path=folder_path, path_in_repo=path_in_repo)

    def snapshot_download(self, *, repo_id: str, allow_patterns: str, local_dir: str) -> str:
        from huggingface_hub import snapshot_download

        return snapshot_download(repo_id=repo_id, allow_patterns=allow_patterns, local_dir=local_dir)
