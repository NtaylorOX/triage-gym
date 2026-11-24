"""Score several agents in ONE Modal container: simulator, agent and Inspect all talk over localhost.

Why: two separate web servers scaled to zero and cold-started in turns, Modal's web proxy cut long
requests, and 35 minutes of two GPUs produced one episode. Here nothing crosses the proxy, there is one
cold start, and the container has a hard timeout.

    modal run --detach src/triage_gym/gpu/eval_box.py

The simulator, matcher and judge (Qwen3-30B-A3B-FP8, thinking off) share one L40S with the 2B agent
(Qwen/Qwen3.5-2B plus LoRA adapters, thinking on unless a run turns it off per request). Memory split and
flags below are **unverified** until the first run; vLLM is pinned to the version that served the earlier
runs. Results print as JSON lines to the app log and are uploaded to the traces dataset on the Hub.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any

import modal

HOURS = float(os.environ.get("TRIAGE_BOX_HOURS", "0.9"))  # hard container timeout, the spend cap
SIM = "Qwen/Qwen3-30B-A3B-FP8"
AGENT = "Qwen/Qwen3.5-2B"
HUB = "NTaylor/triage-gym-checkpoints"
TRACES = "NTaylor/triage-gym-traces"
# name -> (served model, thinking). `think` and `v5a` are LoRA adapters fetched from the Hub.
LORAS = {"think": "sft-think-v5-qwen35-2b@300", "v5a": "sft-v5-qwen35-2b@240"}
RUNS = [  # priority order: if the time runs out, the first rows are the ones that matter
    ("think-ckpt300", "think", True, "heldout"),
    ("base-nothink", AGENT, False, "heldout"),
    ("think-ckpt300", "think", True, "heldout-controls"),
    ("base-nothink", AGENT, False, "heldout-controls"),
    ("base-think", AGENT, True, "heldout"),
    ("v5sft-ckpt240-nothink", "v5a", False, "heldout"),
    ("base-think", AGENT, True, "heldout-controls"),
    ("v5sft-ckpt240-nothink", "v5a", False, "heldout-controls"),
]

app = modal.App("triage-eval-box")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("vllm==0.32.0", "huggingface_hub[hf_transfer]", "inspect-ai>=0.3.283", "openai", "pyyaml")
    .env({"VLLM_USE_FLASHINFER_SAMPLER": "0", "PYTHONPATH": "/root"})
    .add_local_python_source("triage_gym")
    .add_local_dir("cases/heldout", "/root/cases/heldout")
    .add_local_dir("cases/heldout-controls", "/root/cases/heldout-controls")
)
hf_cache = modal.Volume.from_name("triage-hf-cache", create_if_missing=True)


def _fetch_adapter(spec: str) -> str:
    from huggingface_hub import snapshot_download

    run, step = spec.split("@")
    local = snapshot_download(
        repo_id=HUB, allow_patterns=f"runs/{run}/checkpoint-{step}/*", local_dir="/tmp/adapters"
    )
    return f"{local}/runs/{run}/checkpoint-{step}"


def _wait(port: int, proc: subprocess.Popen[bytes], minutes: float) -> None:
    import urllib.request

    end = time.time() + minutes * 60
    while time.time() < end:
        if proc.poll() is not None:
            raise RuntimeError(f"vLLM on port {port} exited with {proc.returncode}")
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5)
            return
        except Exception:
            time.sleep(10)
    raise TimeoutError(f"vLLM on port {port} not healthy after {minutes} min")


def _summarise(log_dir: Path, name: str, cases: str) -> None:
    from inspect_ai.log import read_eval_log

    for path in sorted(log_dir.glob("*.eval")):
        rows: list[dict[str, Any]] = []
        for s in read_eval_log(str(path)).samples or []:
            score = (s.scores or {}).get("triage_score")
            if score is not None and isinstance(score.value, dict):
                rows.append(dict(score.value))
        keys = sorted({k for r in rows for k, v in r.items() if isinstance(v, int | float)})
        mean = {k: round(sum(float(r.get(k, 0)) for r in rows) / len(rows), 3) for k in keys} if rows else {}
        print(
            "RESULT " + json.dumps({"agent": name, "cases": cases, "n": len(rows), "mean": mean}), flush=True
        )


@app.function(
    image=image,
    gpu="L40S",
    timeout=int(HOURS * 3600),
    max_containers=1,
    secrets=[modal.Secret.from_name("triage-gym")],
    volumes={"/root/.cache/huggingface": hf_cache},
)
def score() -> None:
    out = Path("/root/out")
    out.mkdir(exist_ok=True)
    print(
        "VERSIONS "
        + subprocess.run(
            "pip freeze | grep -iE '^(vllm|transformers|torch|inspect)'",
            shell=True,
            capture_output=True,
            text=True,
        ).stdout.replace("\n", " "),
        flush=True,
    )
    sim = subprocess.Popen(
        ["vllm", "serve", SIM, "--served-model-name", SIM, "--port", "8000", "--max-model-len", "8192",
         "--gpu-memory-utilization", "0.76", "--max-num-seqs", "48",
         "--default-chat-template-kwargs", '{"enable_thinking": false}',
         "--enable-auto-tool-choice", "--tool-call-parser", "hermes", "--reasoning-parser", "qwen3"]
    )  # fmt: skip
    _wait(8000, sim, 15)
    adapters = [f"{n}={_fetch_adapter(s)}" for n, s in LORAS.items()]
    agent = subprocess.Popen(
        ["vllm", "serve", AGENT, "--served-model-name", AGENT, "--port", "8001", "--max-model-len", "8192",
         "--gpu-memory-utilization", "0.17", "--max-num-seqs", "24",
         "--default-chat-template-kwargs", '{"enable_thinking": true}',
         "--enable-auto-tool-choice", "--tool-call-parser", "qwen3_coder", "--reasoning-parser", "qwen3",
         "--enable-lora", "--max-lora-rank", "64", "--lora-modules", *adapters]
    )  # fmt: skip
    _wait(8001, agent, 15)
    env = {**os.environ, "MODAL_BASE_URL": "http://127.0.0.1:8000/v1", "MODAL_API_KEY": "x",
           "AGENT_BASE_URL": "http://127.0.0.1:8001/v1", "AGENT_API_KEY": "x"}  # fmt: skip
    off = {
        "model": f"openai-api/modal/{SIM}",
        "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
    }
    roles = [a for r in ("simulator", "matcher", "judge") for a in ("--model-role", f"{r}={json.dumps(off)}")]
    for name, model, think, cases in RUNS:
        log_dir = out / f"{name}-{cases}"
        body = json.dumps({"chat_template_kwargs": {"enable_thinking": think}})
        cmd = ["inspect", "eval", "/root/triage_gym/envs/task.py", "--model", f"openai-api/agent/{model}",
               "--extra-body", body, *roles, "-T", f"cases=/root/cases/{cases}", "-T", "protocol=tools",
               "-T", "prompt=checklist", "-T", "judge=false", "-T", "force_tool=false",
               "--max-connections", "24", "--max-samples", "24", "--no-fail-on-error",
               "--max-tokens", "6144", "--log-dir", str(log_dir)]  # fmt: skip
        subprocess.run(cmd, env=env, check=False)
        _summarise(log_dir, name, cases)
        try:
            from huggingface_hub import HfApi

            HfApi().upload_folder(
                repo_id=TRACES, repo_type="dataset", folder_path=str(log_dir),
                path_in_repo=f"runs/box-{name}-{cases}",
            )  # fmt: skip
        except Exception as e:  # results are already in the app log
            print(f"UPLOAD FAILED {name} {cases}: {e}", flush=True)
    sim.terminate()
    agent.terminate()


@app.local_entrypoint()
def main() -> None:
    score.spawn()
