"""Score an agent on a triage case set: local vLLM agent, remote vLLM (Modal) simulator and matcher.

    python -m triage_gym.gpu.triage_eval --tag base --cases cases/heldout
    python -m triage_gym.gpu.triage_eval --tag grpo --adapter triage-grpo --cases cases/heldout

Uses `tool_choice=auto` (no forcing), the same protocol TRL's rollouts use. The newest checkpoint of
`--adapter` is pulled from the checkpoint repo. Needs `MODAL_BASE_URL` and `MODAL_API_KEY` (or
`VLLM_API_KEY` from the triage-vllm secret) for the simulator. Pushes the Inspect logs as run `triage-<tag>`.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

from triage_gym.sanity.serve_eval import PARSER, PORT, wait_ready

SIM = "openai-api/modal/Qwen/Qwen3-30B-A3B-FP8"


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-2B")
    ap.add_argument("--adapter")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--cases", default="cases/heldout")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--prompt", default="zero_shot")
    ap.add_argument("--max-turns", type=int, default=12)
    ap.add_argument("--logs", type=Path, default=Path("logs"))
    a = ap.parse_args(argv)
    os.environ.setdefault("MODAL_API_KEY", os.environ.get("VLLM_API_KEY", ""))

    cmd = [
        "vllm", "serve", a.model, "--served-model-name", "base", "--port", str(PORT),
        "--max-model-len", "16384",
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
        print(f"EVAL ADAPTER {a.adapter} checkpoint-{step}", flush=True)
        local = snapshot_download(
            repo, allow_patterns=f"runs/{a.adapter}/checkpoint-{step}/*", local_dir="/tmp/ad"
        )
        cmd += ["--enable-lora", "--max-lora-rank", "64", "--lora-modules",
                f"tuned={local}/runs/{a.adapter}/checkpoint-{step}"]  # fmt: skip
        served = "tuned"
    from triage_gym.training.rl import wait_for_simulator

    wait_for_simulator(os.environ["MODAL_BASE_URL"], os.environ["MODAL_API_KEY"])
    server = subprocess.Popen(cmd, env={**os.environ, "VLLM_USE_FLASHINFER_SAMPLER": "0"})
    try:
        wait_ready(server)
        os.environ["LOCAL_API_KEY"], os.environ["LOCAL_BASE_URL"] = "x", f"http://localhost:{PORT}/v1"
        from inspect_ai import eval as inspect_eval

        from triage_gym.envs.task import triage

        task = triage(
            cases=str(Path(a.cases).resolve()), prompt=a.prompt, protocol="tools", judge=False,
            max_turns=a.max_turns, force_tool=False,
        )  # fmt: skip
        logs = inspect_eval(
            task,
            model=f"openai-api/local/{served}",
            model_roles={"simulator": SIM, "matcher": SIM, "judge": SIM},
            epochs=a.epochs,
            log_dir=str(a.logs / a.tag),
            max_connections=32,
            fail_on_error=False,
        )
        for log in logs:
            scores = log.results.scores if log.results else []
            for sc in scores:
                print(
                    "RESULT",
                    a.tag,
                    sc.name,
                    {k: round(v.value, 3) for k, v in sc.metrics.items()},
                    flush=True,
                )
    finally:
        server.terminate()
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "triage_gym.evals.tracing",
            "push",
            str(a.logs / a.tag),
            "--run-id",
            f"triage-{a.tag}",
        ]
    ).returncode


if __name__ == "__main__":
    raise SystemExit(main())
