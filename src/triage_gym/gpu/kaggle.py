"""Kaggle launcher: stage a script kernel, `kaggle kernels push` it (this also runs it), poll, collect.

Confirmed from the kaggle-api docs (2026-10-23): `kernels push -p DIR [--accelerator ID] [-t SECS]`
uploads and runs; `kernels status OWNER/SLUG`; `kernels output OWNER/SLUG -p DIR`. Kaggle secrets
(HF_TOKEN, GH_TOKEN) must be added once in the notebook settings UI; the CLI cannot set them (unverified).
Auth comes from KAGGLE_API_TOKEN or ~/.kaggle/access_token; this module never reads or writes it.
"""

from __future__ import annotations

import json
import subprocess
from collections.abc import Callable, Sequence
from pathlib import Path

from triage_gym.gpu.bootstrap import tail
from triage_gym.gpu.spec import JobSpec

Runner = Callable[[Sequence[str]], str]

HEAD = """\
import os
from kaggle_secrets import UserSecretsClient

secrets = UserSecretsClient()
for name in {secret_names!r}:
    os.environ[name] = secrets.get_secret(name)
"""


def default_runner(args: Sequence[str]) -> str:
    return subprocess.run(args, check=True, capture_output=True, text=True).stdout


def slug(spec: JobSpec) -> str:
    return f"triage-{spec.run_id}"


class KaggleLauncher:
    name = "kaggle"

    def __init__(self, owner: str, workdir: Path, runner: Runner = default_runner) -> None:
        self.owner, self.workdir, self.run = owner, workdir, runner

    def stage(self, spec: JobSpec, accelerator: str = "NvidiaTeslaT4") -> Path:
        folder = self.workdir / spec.run_id
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "run.py").write_text(HEAD.format(secret_names=spec.secret_names) + tail(spec))
        meta = {
            "id": f"{self.owner}/{slug(spec)}",
            "title": slug(spec),
            "code_file": "run.py",
            "language": "python",
            "kernel_type": "script",
            "is_private": True,
            "enable_gpu": True,
            "enable_internet": spec.needs_internet,
            "machine_shape": accelerator,
        }
        (folder / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
        return folder

    def launch(self, spec: JobSpec) -> str:
        folder = self.stage(spec)
        timeout = int(spec.expected_hours * 3600)
        self.run(["kaggle", "kernels", "push", "-p", str(folder), "-t", str(timeout)])
        return f"{self.owner}/{slug(spec)}"

    def status(self, handle: str) -> str:
        """Raw `kaggle kernels status` text; parsed into a state by `state`."""
        return self.run(["kaggle", "kernels", "status", handle])

    @staticmethod
    def state(status_text: str) -> str:
        low = status_text.lower()
        for word, state in (
            ("complete", "done"),
            ("error", "failed"),
            ("cancel", "failed"),
            ("running", "running"),
        ):
            if word in low:
                return state
        return "queued"

    def collect(self, handle: str, dest: Path) -> None:
        self.run(["kaggle", "kernels", "output", handle, "-p", str(dest)])
