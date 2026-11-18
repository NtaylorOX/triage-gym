"""Run a small GRPO trial inside a Kaggle 2xT4 notebook, then score base vs trained on dev cases.

Layout (two T4s, 15 GB each, no bf16, no flash-attn):
  GPU 1: frozen Qwen3-1.7B simulator/matcher (vLLM, port 8001) + `trl vllm-serve` policy rollouts (port 8000)
  GPU 0: the GRPO trainer (LoRA on fp32 weights, fp16 autocast)
Everything is installed into a fresh venv with the versions pinned below, logged to out/versions.txt.
Phases (env TRIAGE_PHASES, comma list): setup, preflight, train, eval. Logs and results land in out/.
Run by the script that `kaggle_bundle.py` writes; not run locally.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import time
import traceback
import urllib.request
from pathlib import Path

ROOT = Path(os.environ.get("TRIAGE_ROOT", "/kaggle/working/repo"))
OUT = Path(os.environ.get("TRIAGE_OUT", "/kaggle/working/out"))
VENV = Path("/tmp/venv")
PY = str(VENV / "bin" / "python")
MODEL = os.environ.get("TRIAGE_MODEL", "Qwen/Qwen3-1.7B")
PINS = [
    "vllm==0.32.0",
    "trl==1.16.0",
    "transformers==5.19.0",
    "peft==0.21.2",
    "accelerate==1.15.0",
    "datasets",
]
SIM_PORT, POLICY_PORT = 8001, 8000
procs: list[subprocess.Popen[bytes]] = []


def log(msg: str) -> None:
    print(f"[kaggle_run {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sh(cmd: str, log_name: str | None = None, env: dict[str, str] | None = None, check: bool = True) -> int:
    """Run a shell command; output goes to out/logs/<log_name> if given, else is printed."""
    log(f"$ {cmd}")
    full_env = {**os.environ, **(env or {})}
    if log_name:
        with open(OUT / "logs" / log_name, "ab") as f:
            return_code = subprocess.run(
                cmd, shell=True, stdout=f, stderr=subprocess.STDOUT, env=full_env
            ).returncode
    else:
        r2 = subprocess.run(cmd, shell=True, capture_output=True, text=True, env=full_env)
        print(r2.stdout + r2.stderr, flush=True)
        return_code = r2.returncode
    if check and return_code:
        raise RuntimeError(f"command failed ({return_code}): {cmd}; see out/logs/{log_name}")
    return return_code


def start(cmd: list[str], log_name: str, env: dict[str, str]) -> subprocess.Popen[bytes]:
    log("start: " + " ".join(cmd))
    logfile = open(OUT / "logs" / log_name, "ab")  # noqa: SIM115 (kept open for the server's lifetime)
    p = subprocess.Popen(
        cmd,
        stdout=logfile,
        stderr=subprocess.STDOUT,
        env={**os.environ, **env},
        start_new_session=True,
    )
    procs.append(p)
    return p


def stop_all() -> None:
    for p in procs:
        if p.poll() is None:
            os.killpg(p.pid, signal.SIGTERM)
    for p in procs:
        try:
            p.wait(60)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
    procs.clear()
    time.sleep(10)  # let the driver release GPU memory


def wait_http(url: str, p: subprocess.Popen[bytes], timeout: float = 1500) -> None:
    end = time.time() + timeout
    while time.time() < end:
        if p.poll() is not None:
            raise RuntimeError(f"server for {url} exited early; see logs")
        try:
            if urllib.request.urlopen(url, timeout=5).status == 200:
                return
        except Exception:
            time.sleep(10)
    raise TimeoutError(url)


def vllm_env(gpu: str) -> dict[str, str]:
    return {
        "CUDA_VISIBLE_DEVICES": gpu,
        "VLLM_USE_FLASHINFER_SAMPLER": "0",
        "TOKENIZERS_PARALLELISM": "false",
    }


def start_simulator(mem: float) -> subprocess.Popen[bytes]:
    p = start(
        [
            PY,
            "-m",
            "vllm.entrypoints.openai.api_server",
            "--model",
            MODEL,
            "--served-model-name",
            "sim",
            "--dtype",
            "float16",
            "--port",
            str(SIM_PORT),
            "--max-model-len",
            "4096",
            "--gpu-memory-utilization",
            str(mem),
            "--enforce-eager",
            "--max-num-seqs",
            "32",
            "--default-chat-template-kwargs",
            '{"enable_thinking": false}',
        ],
        "sim-server.log",
        vllm_env("1"),
    )
    wait_http(f"http://localhost:{SIM_PORT}/v1/models", p)
    return p


def setup() -> None:
    sh("pip install -q uv")
    sh(f"uv venv {VENV} --python 3.12 -q")
    sh(
        f"uv pip install -q --python {PY} {' '.join(PINS)} openai pydantic pyyaml huggingface-hub pip",
        "setup.log",
    )
    sh(f"uv pip install -q --python {PY} --no-deps -e {ROOT}", "setup.log")
    sh(f"{PY} -m pip freeze > {OUT}/versions.txt")
    sh("nvidia-smi > " + str(OUT / "nvidia-smi.txt"))


def evaluate(tag: str, n: int, adapter: str | None) -> None:
    """Serve the base model (plus the adapter) on GPU 0 and the simulator on GPU 1; score dev cases."""
    sim = start_simulator(0.35)
    cmd = [
        PY,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        MODEL,
        "--served-model-name",
        "base",
        "--dtype",
        "float16",
        "--port",
        str(POLICY_PORT),
        "--max-model-len",
        "8192",
        "--gpu-memory-utilization",
        "0.85",
        "--enforce-eager",
        "--max-num-seqs",
        "32",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "hermes",
    ]
    if adapter:
        cmd += ["--enable-lora", "--max-lora-rank", "16", "--lora-modules", f"tuned={adapter}"]
    pol = start(cmd, f"eval-{tag}-policy.log", vllm_env("0"))
    wait_http(f"http://localhost:{POLICY_PORT}/v1/models", pol)
    del sim
    for model in ["base", "tuned"] if adapter else ["base"]:
        sh(
            f"{PY} -m triage_gym.gpu.kaggle_eval --policy-model {model} "
            f"--policy-url http://localhost:{POLICY_PORT}/v1 "
            f"--sim-url http://localhost:{SIM_PORT}/v1 --sim-model sim --cases {ROOT}/cases/dev-v5 --n {n} "
            f"--out {OUT}/eval-{tag}-{model}.json",
            f"eval-{tag}-{model}.log",
        )
    stop_all()


def train(config: str) -> None:
    start_simulator(0.35)
    pol = start(
        [
            PY,
            "-m",
            "trl.scripts.vllm_serve",
            "--model",
            MODEL,
            "--dtype",
            "float16",
            "--port",
            str(POLICY_PORT),
            "--gpu_memory_utilization",
            "0.5",
            "--max_model_len",
            "8192",
            "--enforce_eager",
            "True",
        ],
        "train-policy-server.log",
        vllm_env("1"),
    )
    wait_http(f"http://localhost:{POLICY_PORT}/health/", pol)
    env = {
        "CUDA_VISIBLE_DEVICES": "0",
        "MODAL_BASE_URL": f"http://localhost:{SIM_PORT}/v1",
        "MODAL_API_KEY": "x",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "TOKENIZERS_PARALLELISM": "false",
    }
    try:
        sh(f"cd {ROOT} && {PY} -m triage_gym.rl {ROOT}/{config}", "train.log", env)
    finally:
        stop_all()
        state = sorted((ROOT / "out").glob("*/checkpoint-*/trainer_state.json"))
        if state:
            shutil.copy(state[-1], OUT / "trainer_state.json")


def newest_adapter() -> str | None:
    ckpts = sorted((ROOT / "out").glob("*/checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
    return str(ckpts[-1]) if ckpts and (ckpts[-1] / "adapter_model.safetensors").exists() else None


def main() -> int:
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    phases = os.environ.get("TRIAGE_PHASES", "setup,preflight,train,eval").split(",")
    config = os.environ.get("TRIAGE_CONFIG", "configs/kaggle-grpo-qwen3-1p7b.yaml")
    n_eval = int(os.environ.get("TRIAGE_N_EVAL", "80"))
    status: dict[str, str] = {}
    try:
        for ph in phases:
            log(f"=== phase {ph}")
            try:
                if ph == "setup":
                    setup()
                elif ph == "preflight":
                    evaluate("preflight", int(os.environ.get("TRIAGE_N_PREFLIGHT", "8")), None)
                elif ph == "train":
                    train(config)
                elif ph == "eval":
                    adapter = newest_adapter()
                    if adapter is None:
                        raise RuntimeError("no adapter checkpoint found after training")
                    shutil.copytree(adapter, OUT / "adapter", dirs_exist_ok=True)
                    evaluate("final", n_eval, adapter)
                status[ph] = "ok"
            except Exception:
                status[ph] = "FAILED: " + traceback.format_exc()[-1500:]
                log(status[ph])
                stop_all()
                if ph in ("setup", "train"):
                    break
    finally:
        stop_all()
        (OUT / "status.json").write_text(json.dumps(status, indent=1))
        for p in (ROOT / "out").glob("*/logs"):
            shutil.copytree(p, OUT / "tensorboard", dirs_exist_ok=True)
        log(f"status: {json.dumps(status)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
