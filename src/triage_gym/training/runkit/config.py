"""One config for a whole run (SFT, GRPO, dev evaluation, servers, backup). YAML file plus `key=value`
overrides."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict


class RunConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # models
    model: str = "Qwen/Qwen3-1.7B"  # the policy being trained
    sim_model: str = "Qwen/Qwen3-1.7B"  # the frozen patient simulator and fact matcher
    # Patient simulator and matcher backend: "vllm" (sim_model on sim_url) or "anthropic" (Claude through the
    # Anthropic API; needs ANTHROPIC_API_KEY, or ANTHROPIC_AUTH_TOKEN for an OAuth token; see servers.py).
    sim_backend: str = "vllm"  # or "openai": any OpenAI-compatible API (e.g. NVIDIA), see sim_openai_*
    sim_claude_model: str = "claude-haiku-5-5"
    sim_openai_base_url: str = "https://integrate.api.nvidia.com/v1"
    sim_openai_model: str = "nvidia/nemotron-3-ultra-550b-a55b"
    sim_openai_key_env: str = "NVIDIA_API_KEY"  # name of the env var holding the key, never the key itself
    sim_openai_thinking: bool = (
        False  # False sends chat_template_kwargs enable_thinking=false (short replies)
    )
    sim_max_rpm: int = 0  # cap on requests per minute for the openai backend; 0 = no cap. NVIDIA free: ~15
    sim_concurrency: int = 4  # most Claude calls in flight at once, to stay under rate limits
    sim_max_retries: int = 8  # retries of a 429/503/529 from the Claude API, with backoff
    max_failed_episodes: float = 0.1  # dev evals: more failed episodes than this share stops the run
    agent_thinking: bool = True  # Qwen3 thinking mode for the agent (simulator is always non-thinking)
    precision: str = "fp16"  # "fp16" (T4 has no bf16) or "bf16"
    # data
    cases_dir: str = "cases"  # holds train/ and dev/
    sft_data_dirs: list[str] = [
        "data",
        "/kaggle/input",
    ]  # searched for the sft-*.jsonl files (or sft-data.zip)
    sft_mtmed_train: str = "sft-mtmed.train.jsonl"  # MTMedDialog-derived episodes (private)
    sft_mtmed_val: str = "sft-mtmed.val.jsonl"
    sft_synthetic: str = "sft-think.jsonl"  # synthetic teacher episodes
    # Append a short assistant sign-off after the `dispose` reply in every SFT episode. Without it the model
    # never learns to stop after deciding and calls `dispose` again or rambles until the token cap.
    sft_closing_turn: bool = True
    # Files still missing after the local search are fetched from this private Hub dataset (needs HF_TOKEN):
    # {file name: path in the repo}. Empty = never download.
    sft_hub_repo: str = "NTaylor/triage-gym-data"
    sft_hub_revision: str = "v4-2026-12-01"
    sft_hub_files: dict[str, str] = {}
    # where things run
    trainer_gpu: int = 0  # GPU for SFT and the GRPO trainer (with its colocated vLLM)
    server_gpu: int | None = 1  # GPU for locally started servers; None = share the trainer GPU
    sim_url: str = "http://localhost:8001/v1"  # patient simulator; point at another machine to offload it
    policy_url: str = "http://localhost:8002/v1"  # policy server for dev evals (must see this machine's disk)
    sim_gpu_memory: float = 0.35
    policy_gpu_memory: float = 0.5
    # SFT
    sft: bool = True
    sft_epochs: int = 2
    sft_lr: float = 1e-4
    sft_max_len: int = 4096
    sft_eval_every: int = 40
    sft_batch_accum: int = 8
    sft_max_steps: int = -1
    # GRPO
    continue_from_sft: bool = True
    steps: int = 60
    generations: int = 8
    prompts_per_step: int = 2
    max_completion: int = 4096  # tokens over the whole episode (TRL cannot cap a single turn)
    turn_max_tokens: int = 3000  # per-reply cap in the dev evals; GRPO's own cap is max_completion
    mask_truncated: bool = True  # True: episodes cut off by max_completion get no gradient at all
    # Per-episode question limit, uniform in [lo, hi] (DoctorAgent-RL: 2 to 10); None = max_questions.
    question_budget: list[int] | None = None
    turn_reminder: bool = False  # append "[Questions left: n]" to each patient reply
    rollout_log_every: int = (
        0  # every n-th reward call, write a few training rollouts to transcripts/ (0 = off)
    )
    learning_rate: float = 1e-5
    # TRL advantage scaling: "group" divides by the group's reward std (TRL default; blows up near-tie groups
    # so a tiny cost dominates), "none" only subtracts the group mean (Dr. GRPO), "batch" uses the batch std.
    scale_rewards: str = "group"
    lora_r: int = 16
    vllm_gpu_memory: float = 0.35
    save_every: int = 5
    max_questions: int = 11
    # dev evaluation, early stopping
    eval_every: int = 5  # 0 = no dev eval during training (single-GPU machines)
    early_n: int = 40
    final_n: int = 80
    eval_seeds: int = 1  # final eval: play every case this many times (seeds 0..n-1) and pool
    eval_only: list[str] | None = None  # final eval: just these of base, sft, tuned (default: all that exist)
    eval_tag: str = ""  # file names become eval-<tag>-<model>.json, so a rescoring keeps the earlier files
    patience: int = 3
    # run management
    time_budget_h: float = 10.5
    hf_repo: str | None = "NTaylor/triage-gym-checkpoints"  # None = no backup
    hf_prefix: str = "kaggle-runs"
    runs_dir: str = "runs"
    tracker: str = "mlflow"  # "mlflow" or "none"
    seed: int = 0

    @property
    def dtype(self) -> str:
        return "float16" if self.precision == "fp16" else "bfloat16"

    @property
    def sft_files(self) -> list[str]:
        return [self.sft_mtmed_train, self.sft_mtmed_val, self.sft_synthetic]


SMOKE: dict[str, Any] = {
    "steps": 2,
    "early_n": 4,
    "final_n": 8,
    "eval_every": 1,
    "save_every": 1,
    "sft_max_steps": 4,
    "sft_eval_every": 2,
}


def parse_value(raw: str) -> Any:
    return yaml.safe_load(raw)


def load_config(path: Path | None, overrides: list[str] | None = None, smoke: bool = False) -> RunConfig:
    """YAML file, then the smoke preset, then `key=value` overrides (YAML syntax for the value)."""
    data: dict[str, Any] = yaml.safe_load(path.read_text()) if path else {}
    if smoke:
        data = {**data, **SMOKE}
    for item in overrides or []:
        key, sep, raw = item.partition("=")
        if not sep:
            raise SystemExit(f"override {item!r} must look like key=value")
        data[key.strip()] = parse_value(raw)
    return RunConfig.model_validate(data)


def new_run_id() -> str:
    return time.strftime("%Y%m%d-%H%M%S")
