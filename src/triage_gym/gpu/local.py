"""Local launcher: run the job command on this machine (e.g. the RTX 5080), no quota, no clone.

Use for inference, smoke tests and small-model training. Checkpoints still go to the Hub through the
same TRIAGE_RUN_ID / TRIAGE_HUB_REPO environment, so a local run can move to the cloud by changing the spec.
"""

from __future__ import annotations

import os
import subprocess
from collections.abc import Callable, Mapping

from triage_gym.gpu.spec import JobSpec

Spawn = Callable[[str, Mapping[str, str]], int]


def default_spawn(command: str, env: Mapping[str, str]) -> int:
    return subprocess.Popen(command, shell=True, env=dict(env), start_new_session=True).pid


class LocalLauncher:
    name = "local"

    def __init__(self, spawn: Spawn = default_spawn) -> None:
        self.spawn = spawn

    def launch(self, spec: JobSpec) -> str:
        env = os.environ | {"TRIAGE_RUN_ID": spec.run_id, "TRIAGE_HUB_REPO": spec.hub_repo}
        return f"local:{self.spawn(spec.command, env)}"

    @staticmethod
    def state(handle: str) -> str:
        try:
            os.kill(int(handle.split(":")[1]), 0)
        except ProcessLookupError:
            return "done"
        except PermissionError:
            return "running"
        return "running"
