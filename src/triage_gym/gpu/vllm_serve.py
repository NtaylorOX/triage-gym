"""Serve an open model with vLLM on Modal, behind an OpenAI-compatible endpoint.

    modal deploy src/triage_gym/gpu/vllm_serve.py      # prints the URL
    modal app stop triage-vllm                         # stop it when the batch is done

Point Inspect at it (teacher, simulated patient, matcher) instead of the NVIDIA API:

    export MODAL_BASE_URL=https://<workspace>--triage-vllm-serve.modal.run/v1
    export MODAL_API_KEY=<the VLLM_API_KEY stored in the triage-vllm secret>
    uv run inspect eval ... --model openai-api/modal/Qwen/Qwen3-30B-A3B-FP8

Spend limits (see guard.py): one container, an L40S, a short scale-down window and a hard container
timeout. The GPU bills only while a container is up; stop the app when you are done.
**Unverified:** the model's FP8 repo name, vLLM flags for this version, and that `timeout` ends a
`web_server` container; none of this has run yet.

One-off setup: modal secret create triage-vllm VLLM_API_KEY=$(openssl rand -hex 16)
"""

from __future__ import annotations

import os
import subprocess

import modal

MODEL = "Qwen/Qwen3-30B-A3B-FP8"
GPU = "L40S"
PORT = 8000
# 1 turns thinking on by default (teacher with reasoning); callers that want it off per request
# (simulator, matcher) send chat_template_kwargs {"enable_thinking": false}. Default 0 = off.
THINK = os.environ.get("TRIAGE_SERVE_THINK", "0") == "1"
MAX_HOURS = float(
    os.environ.get("TRIAGE_SERVE_HOURS", "2")
)  # one serving session; the container is killed after this, whatever happens

app = modal.App("triage-vllm")
# No nvcc in the slim image, so FlashInfer's JIT sampler fails at warmup; use vLLM's own sampler.
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("vllm", "huggingface_hub[hf_transfer]")
    .env(
        {"VLLM_USE_FLASHINFER_SAMPLER": "0", "TRIAGE_SERVE_THINK": os.environ.get("TRIAGE_SERVE_THINK", "0")}
    )
)
hf_cache = modal.Volume.from_name("triage-hf-cache", create_if_missing=True)


@app.function(
    image=image,
    gpu=GPU,
    timeout=int(MAX_HOURS * 3600),
    scaledown_window=120,
    max_containers=1,
    secrets=[modal.Secret.from_name("triage-vllm")],
    volumes={"/root/.cache/huggingface": hf_cache},
)
@modal.concurrent(max_inputs=64)
@modal.web_server(PORT, startup_timeout=600)
def serve() -> None:
    cmd = [
        "vllm", "serve", MODEL,
        "--served-model-name", MODEL,
        "--port", str(PORT),
        "--max-model-len", "16384",
        "--gpu-memory-utilization", "0.90",
        "--max-num-seqs", "64",
        "--default-chat-template-kwargs", f"'{{\"enable_thinking\": {str(THINK).lower()}}}'",
        "--reasoning-parser", "qwen3",  # <think> text comes back as reasoning_content
        "--enable-auto-tool-choice", "--tool-call-parser", "hermes",  # Qwen3 tool calls
        "--api-key", "$VLLM_API_KEY",
    ]  # fmt: skip
    subprocess.Popen(" ".join(cmd), shell=True)
