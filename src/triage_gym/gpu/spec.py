"""Provider-neutral description of one training job."""

from __future__ import annotations

from pydantic import BaseModel, Field


class JobSpec(BaseModel):
    """What to run. Secrets are named, never stored: launchers read them from the provider's secret store."""

    run_id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]{2,40}$")
    command: (
        str  # run in the cloned repo, e.g. "python -m triage_gym.training.train --config configs/sft.yaml"
    )
    hub_repo: str  # private model repo holding checkpoints, e.g. "NtaylorOX/triage-gym-ckpt"
    repo_url: str = "https://github.com/NtaylorOX/triage-gym.git"
    repo_ref: str = "main"
    gpu: str = "L4"  # Modal GPU name (see gpus.py); moving a run up to a bigger GPU is a change to this field
    min_vram_gb: int = 15
    providers: list[str] | None = None  # override the default rotation order, e.g. ["local"]
    modal_secret: str = "triage-gym"  # Modal Secret holding HF_TOKEN and GH_TOKEN
    extra_secrets: list[str] = Field(default_factory=list)  # e.g. triage-vllm (simulator key)
    expected_hours: float = 6.0  # one session; the job must checkpoint and exit before its limit
    needs_internet: bool = True
    pip_extras: list[str] = Field(default_factory=lambda: ["train"])
    cuda_devel: bool = (
        False  # Modal: build on an nvidia/cuda *-devel image (has nvcc) so kernel wheels can compile
    )
    build_pip: list[str] = Field(default_factory=list)  # Modal: pip-installed at image build, not at run time
    build_kernels: list[str] = Field(
        default_factory=list
    )  # Modal: built after build_pip with --no-build-isolation
    secret_names: list[str] = Field(default_factory=lambda: ["HF_TOKEN", "GH_TOKEN"])
