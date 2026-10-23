"""Provider-neutral description of one training job."""

from __future__ import annotations

from pydantic import BaseModel, Field


class JobSpec(BaseModel):
    """What to run. Secrets are named, never stored: launchers read them from the provider's secret store."""

    run_id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]{2,40}$")
    command: str  # run inside the cloned repo, e.g. "python -m triage_gym.train --config configs/sft.yaml"
    hub_repo: str  # private model repo holding checkpoints, e.g. "NtaylorOX/triage-gym-ckpt"
    repo_url: str = "https://github.com/NtaylorOX/triage-gym.git"
    repo_ref: str = "main"
    min_vram_gb: int = 15
    expected_hours: float = 6.0  # one session; the job must checkpoint and exit before its limit
    needs_internet: bool = True
    pip_extras: list[str] = Field(default_factory=lambda: ["train"])
    secret_names: list[str] = Field(default_factory=lambda: ["HF_TOKEN", "GH_TOKEN"])
