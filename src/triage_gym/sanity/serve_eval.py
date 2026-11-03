"""Run the GSM8K Inspect task against a model served by vLLM in this container, then push the logs.

    python -m triage_gym.sanity.serve_eval --tag base --split test --n 500
    python -m triage_gym.sanity.serve_eval --tag sft --adapter sanity-sft --split test --n 500
    python -m triage_gym.sanity.serve_eval --tag train --split train --n 1500 --samples 2 \\
        --rft-out data/rft.jsonl

One container, one GPU: vLLM starts, the eval runs, vLLM stops, so the GPU bills for minutes. `--adapter` is a
run id whose newest checkpoint is pulled from the checkpoint repo (checkpoint.py) and served as a LoRA module.
Not run until the first Modal job; flags of `vllm serve` follow `gpu/vllm_agent.py`.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
import urllib.request
from collections.abc import Sequence
from pathlib import Path

PORT = 8000
PARSER = "qwen3_coder"


def wait_ready(server: subprocess.Popen[bytes], timeout: float = 900) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if server.poll() is not None:
            raise RuntimeError("vLLM exited during startup")
        try:
            req = urllib.request.Request(
                f"http://localhost:{PORT}/v1/models", headers={"Authorization": "Bearer x"}
            )
            if urllib.request.urlopen(req, timeout=5).status == 200:
                return
        except Exception:
            time.sleep(5)
    raise TimeoutError("vLLM did not come up")


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-2B")
    ap.add_argument("--adapter", help="checkpoint-repo run id of a LoRA to serve")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--samples", type=int, default=1, help="episodes per problem (epochs)")
    ap.add_argument("--rft-out", type=Path)
    ap.add_argument("--logs", type=Path, default=Path("logs"))
    ap.add_argument(
        "--force-tool", action="store_true", help="tool_choice=any (newer vLLM may guide it as JSON)"
    )
    a = ap.parse_args(argv)

    cmd = [
        "vllm", "serve", a.model, "--served-model-name", "base", "--port", str(PORT),
        "--max-model-len", "8192",
        "--gpu-memory-utilization", "0.90", "--max-num-seqs", "64",
        "--default-chat-template-kwargs", '{"enable_thinking": false}',
        "--enable-auto-tool-choice", "--tool-call-parser", PARSER, "--api-key", "x",
    ]  # fmt: skip
    served = "base"
    if a.adapter:
        from huggingface_hub import HfApi, snapshot_download

        from triage_gym.gpu.checkpoint import latest_step

        repo = os.environ["TRIAGE_HUB_REPO"]
        step = latest_step(list(HfApi().list_repo_files(repo)), a.adapter)
        if step is None:
            raise SystemExit(f"no checkpoint for run {a.adapter!r}")
        local = snapshot_download(
            repo, allow_patterns=f"runs/{a.adapter}/checkpoint-{step}/*", local_dir="/tmp/ad"
        )
        cmd += [
            "--enable-lora",
            "--max-lora-rank",
            "64",
            "--lora-modules",
            f"tuned={local}/runs/{a.adapter}/checkpoint-{step}",
        ]
        served = "tuned"
    # The slim image has no nvcc, so FlashInfer's JIT sampler crashes at warmup (docs/vllm-modal.md).
    versions = subprocess.run(
        [sys.executable, "-m", "pip", "list", "--format=freeze"], capture_output=True, text=True
    ).stdout.splitlines()
    wanted = ("vllm==", "transformers==", "torch==", "flashinfer", "openai==", "inspect-ai==")
    found = [v for v in versions if v.lower().startswith(wanted)]
    print("VERSIONS", found, flush=True)
    (a.logs / a.tag).mkdir(parents=True, exist_ok=True)
    (a.logs / a.tag / "versions.txt").write_text("\n".join(found) + "\n")
    server = subprocess.Popen(cmd, env={**os.environ, "VLLM_USE_FLASHINFER_SAMPLER": "0"})
    try:
        wait_ready(server)
        os.environ["OPENAI_API_BASE"] = os.environ["VLLM_BASE_URL"] = f"http://localhost:{PORT}/v1"
        os.environ["LOCAL_API_KEY"], os.environ["LOCAL_BASE_URL"] = "x", f"http://localhost:{PORT}/v1"
        from inspect_ai import eval as inspect_eval

        from triage_gym.sanity.task import gsm8k_tools

        log_dir = a.logs / a.tag
        logs = inspect_eval(
            gsm8k_tools(split=a.split, n=a.n, offset=a.offset, force_tool=a.force_tool),
            model=f"openai-api/local/{served}",
            epochs=a.samples,
            log_dir=str(log_dir),
            max_connections=64,
            fail_on_error=False,
        )
        for log in logs:
            print(a.tag, log.status, log.results.scores[0].metrics if log.results else None, flush=True)
        if a.rft_out:
            from triage_gym.sanity.rft_data import main as rft_main

            rft_main([str(p) for p in log_dir.glob("*.eval")] + ["--out", str(a.rft_out)])
    finally:
        server.terminate()
    rc = subprocess.run(
        [
            sys.executable,
            "-m",
            "triage_gym.tracing",
            "push",
            str(a.logs / a.tag),
            "--run-id",
            f"sanity-{a.tag}",
        ]
    ).returncode
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
