import json
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from triage_gym.gpu import checkpoint, guard
from triage_gym.gpu.guard import SpendGuardError
from triage_gym.gpu.kaggle import KaggleLauncher
from triage_gym.gpu.local import LocalLauncher
from triage_gym.gpu.modal import ModalLauncher
from triage_gym.gpu.profiles import PROFILES
from triage_gym.gpu.quota import Ledger
from triage_gym.gpu.rotate import Launcher, plan, submit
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


def test_modal_stage_and_launch(tmp_path: Path) -> None:
    cli = FakeCli()
    launcher = ModalLauncher(tmp_path, Ledger(tmp_path / "q.json"), cli)
    handle = launcher.launch(spec(gpu="L40S", expected_hours=2))
    assert handle == "triage-sft-001"
    assert cli.calls[0][:3] == ["modal", "run", "--detach"]
    code = (tmp_path / "modal-sft-001" / "modal_app.py").read_text()
    compile(code, "modal_app.py", "exec")
    assert "gpu='L40S'" in code and "timeout=7200" in code and "triage-gym" in code
    compile((tmp_path / "modal-sft-001" / "job.py").read_text(), "job.py", "exec")


def test_modal_state_parsing() -> None:
    rows = json.dumps([{"Description": "triage-sft-001", "State": "stopped"}])
    assert ModalLauncher.state(rows, "triage-sft-001") == "done"
    assert ModalLauncher.state("[]", "triage-sft-001") == "queued"


def test_moving_up_is_a_spec_change_and_costs_more(tmp_path: Path) -> None:
    launchers: dict[str, Launcher] = {
        "modal": ModalLauncher(tmp_path, Ledger(tmp_path / "q.json"), FakeCli())
    }
    ledger = Ledger(tmp_path / "q.json")
    assert plan(spec(gpu="L4", min_vram_gb=40), ledger, launchers, NOW) == []
    assert plan(spec(gpu="L40S", min_vram_gb=40), ledger, launchers, NOW) == ["modal"]
    submit(spec(gpu="L40S", expected_hours=2), ledger, launchers, NOW)
    assert ledger.used("modal", PROFILES["modal"].limit, NOW) == pytest.approx(4.88)


def test_rotation_falls_through_to_next_provider(tmp_path: Path) -> None:
    launchers: dict[str, Launcher] = {
        "modal": ModalLauncher(tmp_path, Ledger(tmp_path / "q.json"), FakeCli()),
        "kaggle": KaggleLauncher("me", tmp_path, FakeCli()),
    }
    ledger = Ledger(tmp_path / "q.json")
    ledger.record("modal", 24.9, run_id="x", at=NOW)
    assert plan(spec(), ledger, launchers, NOW) == ["kaggle"]


def test_local_provider_by_override(tmp_path: Path) -> None:
    seen: list[tuple[str, dict[str, str]]] = []

    def fake_spawn(cmd: str, env: Mapping[str, str]) -> int:
        seen.append((cmd, dict(env)))
        return 4242

    launchers: dict[str, Launcher] = {
        "local": LocalLauncher(fake_spawn),
        "modal": ModalLauncher(tmp_path, Ledger(tmp_path / "q.json"), FakeCli()),
    }
    s = spec(providers=["local"])
    assert submit(s, Ledger(tmp_path / "q.json"), launchers, NOW) == ("local", "local:4242")
    assert seen[0][1]["TRIAGE_RUN_ID"] == "sft-001" and seen[0][0] == "echo hi"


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
    checkpoint.push_logs(hub, "u/ckpt", "a", tmp_path)
    assert hub.uploads[-1] == "runs/a/logs"


def test_train_config_and_resume_plumbing(tmp_path: Path) -> None:
    from triage_gym.training.train import load_config, prepare_resume, step_of

    cfg = load_config(Path("configs/sft-qwen35-2b.yaml"))
    assert cfg.save_steps <= cfg.max_steps and cfg.base_model
    assert prepare_resume(None, "u/ckpt", "a", tmp_path) is None
    hub = FakeHub(["runs/a/checkpoint-25/adapter.safetensors"])
    folder = prepare_resume(hub, "u/ckpt", "a", tmp_path)
    assert folder is not None and step_of(folder) == 25


def test_modal_guard_refuses(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "q.json")
    cli = FakeCli()
    launcher = ModalLauncher(tmp_path, ledger, cli)
    for bad in (
        spec(gpu="H100", expected_hours=5),  # over the 80 GB cards' own 4.5 h limit
        spec(gpu="H100", expected_hours=4.5),  # worst case $22.2 > $22
        spec(gpu="B200"),  # not allowlisted
        spec(expected_hours=7),
        spec(gpu="A100-40GB", expected_hours=5),
    ):
        with pytest.raises(SpendGuardError):
            launcher.launch(bad)
    ledger.record("modal", 24.0, run_id="x")
    with pytest.raises(SpendGuardError):
        launcher.launch(spec(expected_hours=2))
    assert cli.calls == []


def test_modal_guard_allows_h100_within_big_limits(tmp_path: Path) -> None:
    assert guard.check(spec(gpu="H100", expected_hours=4), 0.0) == 19.75
    with pytest.raises(SpendGuardError):  # the monthly cap still applies
        guard.check(spec(gpu="H100", expected_hours=4), 6.0)


def test_guard_estimate_and_generated_app_limits(tmp_path: Path) -> None:
    assert guard.estimate(spec(gpu="L4", expected_hours=6)) == 6.0
    launcher = ModalLauncher(tmp_path, Ledger(tmp_path / "q.json"), FakeCli())
    launcher.launch(spec(gpu="L4", expected_hours=1))
    code = (tmp_path / "modal-sft-001" / "modal_app.py").read_text()
    assert "max_containers=1" in code and "retries" not in code and "timeout=3600" in code
