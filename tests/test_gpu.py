import json
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from triage_gym.gpu import checkpoint
from triage_gym.gpu.kaggle import KaggleLauncher
from triage_gym.gpu.profiles import PROFILES
from triage_gym.gpu.quota import Ledger
from triage_gym.gpu.rotate import plan, submit
from triage_gym.gpu.spec import JobSpec

NOW = datetime(2026, 10, 23, tzinfo=UTC)


def spec(**kw: object) -> JobSpec:
    base: dict[str, object] = {"run_id": "sft-001", "command": "echo hi", "hub_repo": "u/ckpt"}
    return JobSpec.model_validate(base | kw)


class FakeCli:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def __call__(self, args: Sequence[str]) -> str:
        self.calls.append(list(args))
        return ""


def test_stage_writes_metadata_and_runner(tmp_path: Path) -> None:
    folder = KaggleLauncher("me", tmp_path).stage(spec())
    meta = json.loads((folder / "kernel-metadata.json").read_text())
    assert meta["id"] == "me/triage-sft-001" and meta["enable_gpu"] is True
    assert meta["kernel_type"] == "script" and meta["is_private"] is True
    code = (folder / "run.py").read_text()
    compile(code, "run.py", "exec")
    assert "HF_TOKEN" in code and "hf_" not in code  # secret names only


def test_launch_pushes_with_timeout(tmp_path: Path) -> None:
    cli = FakeCli()
    handle = KaggleLauncher("me", tmp_path, cli).launch(spec(expected_hours=2))
    assert handle == "me/triage-sft-001"
    assert cli.calls[0][:3] == ["kaggle", "kernels", "push"] and cli.calls[0][-2:] == ["-t", "7200"]


def test_state_parsing() -> None:
    assert KaggleLauncher.state('has status "KernelWorkerStatus.COMPLETE"') == "done"
    assert KaggleLauncher.state('status "KernelWorkerStatus.RUNNING"') == "running"
    assert KaggleLauncher.state("KernelWorkerStatus.ERROR") == "failed"


def test_ledger_rolling_window(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "q.json")
    limit = PROFILES["kaggle"].limit
    ledger.record("kaggle", 20, run_id="a", at=NOW - timedelta(days=8))
    ledger.record("kaggle", 25, run_id="b", at=NOW - timedelta(days=1))
    assert ledger.remaining("kaggle", limit, NOW) == 5


def test_plan_skips_exhausted_provider_and_submit_records(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "q.json")
    launchers = {"kaggle": KaggleLauncher("me", tmp_path, FakeCli())}
    assert plan(spec(), ledger, launchers, NOW) == ["kaggle"]
    name, handle = submit(spec(), ledger, launchers, NOW)
    assert (name, handle) == ("kaggle", "me/triage-sft-001")
    assert ledger.used("kaggle", PROFILES["kaggle"].limit, NOW) == 6
    for _ in range(4):
        ledger.record("kaggle", 6, run_id="x", at=NOW)
    assert plan(spec(), ledger, launchers, NOW) == []
    with pytest.raises(RuntimeError):
        submit(spec(), ledger, launchers, NOW)


def test_plan_respects_vram(tmp_path: Path) -> None:
    launchers = {"kaggle": KaggleLauncher("me", tmp_path, FakeCli())}
    assert plan(spec(min_vram_gb=40), Ledger(tmp_path / "q.json"), launchers, NOW) == []


class FakeHub:
    def __init__(self, files: list[str]) -> None:
        self.files = files
        self.uploads: list[str] = []
        self.downloads: list[str] = []

    def list_repo_files(self, repo_id: str) -> list[str]:
        return self.files

    def upload_folder(self, *, repo_id: str, folder_path: str, path_in_repo: str) -> object:
        self.uploads.append(path_in_repo)
        return None

    def snapshot_download(self, *, repo_id: str, allow_patterns: str, local_dir: str) -> str:
        self.downloads.append(allow_patterns)
        return local_dir


def test_resume_picks_newest_step_of_this_run(tmp_path: Path) -> None:
    hub = FakeHub(
        [
            "runs/a/checkpoint-100/x.bin",
            "runs/a/checkpoint-900/x.bin",
            "runs/b/checkpoint-5000/x.bin",
            "README.md",
        ]
    )
    out = checkpoint.resume(hub, "u/ckpt", "a", tmp_path)
    assert out == tmp_path / "runs" / "a" / "checkpoint-900"
    assert hub.downloads == ["runs/a/checkpoint-900/*"]


def test_resume_fresh_run_and_push(tmp_path: Path) -> None:
    hub = FakeHub([])
    assert checkpoint.resume(hub, "u/ckpt", "a", tmp_path) is None
    checkpoint.push(hub, "u/ckpt", "a", 200, tmp_path)
    assert hub.uploads == ["runs/a/checkpoint-200"]
