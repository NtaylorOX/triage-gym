"""Serve a small Qwen3 agent (base model plus optional LoRA adapters from the Hub) with vLLM on Modal.

    TRIAGE_AGENT_MODEL=Qwen/Qwen3-1.7B TRIAGE_AGENT_TAG=1p7b TRIAGE_AGENT_LORAS=sft17=sft-qwen3-1p7b \\
        modal deploy src/triage_gym/gpu/vllm_agent.py
    modal app stop triage-agent-1p7b --yes            # when the batch is done

`TRIAGE_AGENT_LORAS` is `name=run_id[@step],...`: each run's newest checkpoint (or the
given step) is fetched from the checkpoint repo
(`runs/<run_id>/checkpoint-<step>/`, see checkpoint.py) and served under `name`, next to the base, so one
server answers for the baseline and the fine-tuned agent. Same no-thinking settings as
vllm_serve.py; `TRIAGE_AGENT_PARSER` picks the tool-call parser
(hermes for Qwen3, qwen3_coder for Qwen3.5). One L4, one container, hard timeout; the GPU bills only
while the container is up.
"""

from __future__ import annotations

import os
import subprocess

import modal

MODEL = os.environ.get("TRIAGE_AGENT_MODEL", "Qwen/Qwen3-1.7B")
TAG = os.environ.get("TRIAGE_AGENT_TAG", "1p7b")
LORAS = os.environ.get("TRIAGE_AGENT_LORAS", "")  # "name=run_id,name2=run_id2"
# Qwen3 uses hermes; Qwen3.5 writes XML tool calls and works with qwen3_coder (checked 2026-10-25).
PARSER = os.environ.get("TRIAGE_AGENT_PARSER", "hermes")
HUB_REPO = os.environ.get("TRIAGE_HUB_REPO", "NTaylor/triage-gym-checkpoints")
THINK = os.environ.get("TRIAGE_AGENT_THINK", "0") == "1"  # default chat-template thinking
GPU = os.environ.get("TRIAGE_AGENT_GPU", "L4")
PORT = 8000
MAX_HOURS = float(os.environ.get("TRIAGE_AGENT_HOURS", "1.5"))

app = modal.App(f"triage-agent-{TAG}")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("vllm", "huggingface_hub[hf_transfer]")
    .env(
        {
            "VLLM_USE_FLASHINFER_SAMPLER": "0",
            "TRIAGE_AGENT_MODEL": MODEL,
            "TRIAGE_AGENT_TAG": TAG,
            "TRIAGE_AGENT_LORAS": LORAS,
            "TRIAGE_AGENT_PARSER": PARSER,
            "TRIAGE_AGENT_THINK": os.environ.get("TRIAGE_AGENT_THINK", "0"),
            "TRIAGE_HUB_REPO": HUB_REPO,
        }
    )
)
hf_cache = modal.Volume.from_name("triage-hf-cache", create_if_missing=True)


def fetch_adapter(run: str) -> str:
    """Download the newest (or `run_id@step`) checkpoint and return the folder holding the adapter."""
    from huggingface_hub import HfApi, snapshot_download

    from triage_gym.gpu.checkpoint import latest_step

    run_id, _, pinned = run.partition("@")
    step = int(pinned) if pinned else latest_step(list(HfApi().list_repo_files(HUB_REPO)), run_id)
    if step is None:
        raise RuntimeError(f"no checkpoint for run {run_id!r} in {HUB_REPO}")
    local = snapshot_download(
        repo_id=HUB_REPO, allow_patterns=f"runs/{run_id}/checkpoint-{step}/*", local_dir="/tmp/adapters"
    )
    return f"{local}/runs/{run_id}/checkpoint-{step}"


@app.function(
    image=image.add_local_python_source("triage_gym"),
    gpu=GPU,
    timeout=int(MAX_HOURS * 3600),
    scaledown_window=120,
    max_containers=1,
    secrets=[modal.Secret.from_name("triage-vllm"), modal.Secret.from_name("triage-gym")],
    volumes={"/root/.cache/huggingface": hf_cache},
)
@modal.concurrent(max_inputs=64)
@modal.web_server(PORT, startup_timeout=900)
def serve() -> None:
    cmd = [
        "vllm", "serve", MODEL,
        "--served-model-name", MODEL,
        "--port", str(PORT),
        "--max-model-len", "16384",
        "--gpu-memory-utilization", "0.90",
        "--max-num-seqs", "64",
        "--default-chat-template-kwargs", f"'{{\"enable_thinking\": {str(THINK).lower()}}}'",
        "--reasoning-parser", "qwen3",
        "--enable-auto-tool-choice", "--tool-call-parser", PARSER,
        "--api-key", "$VLLM_API_KEY",
    ]  # fmt: skip
    if LORAS:
        pairs = [p.split("=", 1) for p in LORAS.split(",")]
        cmd += ["--enable-lora", "--max-lora-rank", "64", "--lora-modules"]
        cmd += [f"{name}={fetch_adapter(run)}" for name, run in pairs]
    subprocess.Popen(" ".join(cmd), shell=True)
