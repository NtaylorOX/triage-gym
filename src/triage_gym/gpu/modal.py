"""Modal launcher: stage a one-file Modal app, start it detached, look it up with `modal app list`.

Docs read 2026-10-23: `gpu=` takes names like "L4"/"L40S"/"A100-40GB" or a fallback list; `timeout` is
1 s to 24 h per attempt; Secrets via `modal secret create NAME KEY=VALUE` and `Secret.from_name`;
`modal run --detach` keeps the app alive after the client exits; `modal app list --json` exists.
`max_containers` caps concurrent containers (scale guide). Spend limits: see guard.py.
**Unverified:** that `spawn()` from a detached local entrypoint returns at once while the function runs
on, and the field names in the `app list --json` rows.

One-off setup (keys stay in your shell, never in the repo):
    modal secret create triage-gym HF_TOKEN=$HF_TOKEN
"""

from __future__ import annotations

import json
from pathlib import Path

from triage_gym.gpu import guard
from triage_gym.gpu.bootstrap import local_tail
from triage_gym.gpu.kaggle import Runner, default_runner
from triage_gym.gpu.profiles import PROFILES
from triage_gym.gpu.quota import Ledger
from triage_gym.gpu.spec import JobSpec

APP = """\
import modal

IGNORE = [".git", ".venv", "**/__pycache__", ".gpu-jobs", "*.pt", "*.safetensors"]

app = modal.App({app_name!r})
image = (
    {base_image}
    .apt_install("git", "build-essential"){build_steps}
    .add_local_file({job_path!r}, "/root/job.py")
    .add_local_dir({repo_dir!r}, "/root/repo", ignore=IGNORE)
)
hf_cache = modal.Volume.from_name("triage-hf-cache", create_if_missing=True)


@app.function(
    image=image,
    gpu={gpu!r},
    timeout={timeout},
    max_containers=1,
    secrets=[modal.Secret.from_name(n) for n in {secrets!r}],
    volumes={{"/root/.cache/huggingface": hf_cache}},
)
def train() -> int:
    code = open("/root/job.py").read()
    exec(compile(code, "job.py", "exec"), {{"__name__": "__job__"}})
    return 0


@app.local_entrypoint()
def main() -> None:
    train.spawn()
"""


# The local checkout is shipped into the image: no clone, no GH_TOKEN.
REPO_ROOT = Path(__file__).resolve().parents[3]


BASE_SLIM = 'modal.Image.debian_slim(python_version="3.12")'
BASE_CUDA = 'modal.Image.from_registry("nvidia/cuda:13.0.0-devel-ubuntu22.04", add_python="3.12")'


# The torch that vllm installs is built for CUDA 13.0, so nvcc must match; L4 and L40S are both sm_89.
KERNEL_ENV = "CC=gcc CXX=g++ TORCH_CUDA_ARCH_LIST=8.9 FLASH_ATTN_CUDA_ARCHS=89 MAX_JOBS=4"


def build_steps(spec: JobSpec) -> str:
    """Image-build layers for heavy dependencies, so they are not installed on the billed GPU at run time.

    Kernel packages (flash-attn, causal-conv1d) go last, with --no-build-isolation, so they see the torch the
    earlier packages brought in. Image builds are not GPU time; their CPU cost is unchecked.
    """
    steps = ""
    if spec.build_pip:
        steps += f"\n    .pip_install(*{spec.build_pip!r})"
    if spec.build_kernels:
        names = " ".join(spec.build_kernels)
        steps += f'\n    .run_commands("{KERNEL_ENV} pip install --no-build-isolation {names}")'
    return steps


def app_name(spec: JobSpec) -> str:
    return f"triage-{spec.run_id}"


class ModalLauncher:
    name = "modal"

    def __init__(self, workdir: Path, ledger: Ledger, runner: Runner = default_runner) -> None:
        self.workdir, self.ledger, self.run = workdir, ledger, runner

    def stage(self, spec: JobSpec) -> Path:
        folder = self.workdir / f"modal-{spec.run_id}"
        folder.mkdir(parents=True, exist_ok=True)
        timeout = min(int(spec.expected_hours * 3600), 24 * 3600)
        app = APP.format(
            app_name=app_name(spec),
            job_path=str(folder / "job.py"),
            repo_dir=str(REPO_ROOT),
            gpu=spec.gpu,
            timeout=timeout,
            secrets=[spec.modal_secret, *spec.extra_secrets],
            base_image=BASE_CUDA if spec.cuda_devel else BASE_SLIM,
            build_steps=build_steps(spec),
        )
        (folder / "job.py").write_text(local_tail(spec))
        (folder / "modal_app.py").write_text(app)
        return folder / "modal_app.py"

    def launch(self, spec: JobSpec) -> str:
        limit = PROFILES["modal"].limit
        guard.check(spec, self.ledger.used("modal", limit))
        path = self.stage(spec)
        self.run(["modal", "run", "--detach", str(path)])
        return app_name(spec)

    def status(self, handle: str) -> str:
        return self.run(["modal", "app", "list", "--json"])

    @staticmethod
    def state(list_json: str, handle: str) -> str:
        """Best-effort: find the row mentioning `handle` and map any state-like string in it."""
        try:
            rows = json.loads(list_json)
        except json.JSONDecodeError:
            return "queued"
        for row in rows:
            values = [str(v).lower() for v in row.values()] if isinstance(row, dict) else []
            if handle in values or any(handle in v for v in values):
                if any("stopped" in v for v in values):
                    return "done"
                if any("ephemeral" in v or "running" in v or "deployed" in v for v in values):
                    return "running"
        return "queued"

    def logs(self, handle: str) -> str:
        return self.run(["modal", "app", "logs", handle])
