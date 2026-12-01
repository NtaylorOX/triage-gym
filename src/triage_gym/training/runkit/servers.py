"""vLLM servers for the patient simulator and the dev-evaluation policy, started where the config says.

`sim` answers the matcher and simulator prompts (frozen model, thinking off). `policy` holds the base
model and loads
LoRA adapters while running, so each dev evaluation can play the newest adapter. A server is only started
here when
its URL points at this machine; set `sim_url` to another machine (started there with `scripts/serve.py`)
to offload it.
The policy server loads adapters by path, so it must run on the machine that trains.
"""

from __future__ import annotations

import contextlib
import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

from triage_gym.core.episode import Complete
from triage_gym.training.runkit.config import RunConfig

ROLES = ("sim", "policy")


def folder(cfg: RunConfig) -> Path:
    """Where server logs and pids live; shared by every stage and by `scripts/serve.py`."""
    return Path(cfg.runs_dir) / "servers"


def is_local(url: str) -> bool:
    return urlparse(url).hostname in ("localhost", "127.0.0.1", "0.0.0.0")


def port_of(url: str) -> int:
    return urlparse(url).port or 80


def build_command(cfg: RunConfig, role: str, host: str = "127.0.0.1") -> list[str]:
    """The `vllm.entrypoints.openai.api_server` command line for a role (pure, so it can be tested)."""
    if role == "sim":
        return [
            sys.executable,
            "-m",
            "vllm.entrypoints.openai.api_server",
            "--model",
            cfg.sim_model,
            "--served-model-name",
            "sim",
            "--dtype",
            cfg.dtype,
            "--host",
            host,
            "--port",
            str(port_of(cfg.sim_url)),
            "--max-model-len",
            "4096",
            "--gpu-memory-utilization",
            str(cfg.sim_gpu_memory),
            "--enforce-eager",
            "--max-num-seqs",
            "64",
            "--default-chat-template-kwargs",
            '{"enable_thinking": false}',
        ]
    if role == "policy":
        return [
            sys.executable,
            "-m",
            "vllm.entrypoints.openai.api_server",
            "--model",
            cfg.model,
            "--served-model-name",
            "base",
            "--dtype",
            cfg.dtype,
            "--host",
            host,
            "--port",
            str(port_of(cfg.policy_url)),
            "--max-model-len",
            "8192",
            "--gpu-memory-utilization",
            str(cfg.policy_gpu_memory),
            "--enforce-eager",
            "--max-num-seqs",
            "32",
            "--enable-lora",
            "--max-lora-rank",
            str(max(cfg.lora_r, 16)),
            "--enable-auto-tool-choice",
            "--tool-call-parser",
            "hermes",
            "--reasoning-parser",
            "qwen3",
        ]
    raise ValueError(f"unknown role {role!r}; choose from {ROLES}")


def server_env(cfg: RunConfig) -> dict[str, str]:
    gpu = cfg.server_gpu if cfg.server_gpu is not None else cfg.trainer_gpu
    return {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": str(gpu),
        "VLLM_USE_FLASHINFER_SAMPLER": "0",
        "VLLM_ALLOW_RUNTIME_LORA_UPDATING": "True",
    }


def log_excerpt(log: Path | None, tail: int = 4000) -> str:
    """The first error lines (the root cause) and the end of a server log, for failure messages."""
    if log is None or not log.exists():
        return ""
    text = log.read_text(errors="replace")
    errors = [ln for ln in text.splitlines() if "Error" in ln or "ERROR" in ln][:12]
    return "first errors:\n" + "\n".join(errors) + "\n--- end of log:\n" + text[-tail:]


def wait_ready(
    url: str, proc: subprocess.Popen[bytes] | None, log: Path | None, timeout: float = 1200
) -> None:
    t0 = time.time()
    while True:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"server for {url} exited; log: {log}\n{log_excerpt(log)}")
        try:
            if urllib.request.urlopen(f"{url}/models", timeout=5).status == 200:
                return
        except Exception:
            time.sleep(10)
        if time.time() - t0 > timeout:
            raise TimeoutError(f"{url} did not come up within {timeout:.0f}s")


def start(cfg: RunConfig, roles: list[str], folder: Path, host: str = "127.0.0.1") -> None:
    """Start the servers (detached, so they outlive this script) and wait until they answer."""
    folder.mkdir(parents=True, exist_ok=True)
    for role in roles:
        url = cfg.sim_url if role == "sim" else cfg.policy_url
        if not is_local(url) and host == "127.0.0.1":
            print(
                f"{role} server is at {url}, not on this machine: start it there with scripts/serve.py",
                flush=True,
            )
            continue
        try:
            urllib.request.urlopen(f"{url}/models", timeout=3)
            print(f"{role} server already answering at {url}", flush=True)
            continue
        except Exception:
            pass
        log = folder / f"{role}-server.log"
        log_file = open(log, "wb")  # noqa: SIM115  stays open for the life of the server
        proc = subprocess.Popen(
            build_command(cfg, role, host),
            stdout=log_file,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env=server_env(cfg),
        )
        with open(folder / "servers.pids", "a") as f:
            f.write(f"{role} {proc.pid}\n")
        # One at a time: vLLM checks free GPU memory while starting, so two servers launching together
        # on the same GPU fail with "Engine core initialization failed".
        t0 = time.time()
        wait_ready(f"http://127.0.0.1:{port_of(url)}/v1", proc, log)
        print(f"{role} server ready after {time.time() - t0:.0f}s at {url}", flush=True)


def stop(folder: Path) -> None:
    pids = folder / "servers.pids"
    if not pids.exists():
        return
    for line in pids.read_text().splitlines():
        role, pid = line.split()
        try:
            os.killpg(int(pid), signal.SIGTERM)
            print(f"stopped {role} server ({pid})", flush=True)
        except ProcessLookupError:
            pass
    pids.unlink()


CLAUDE_CALLS = {"calls": 0, "input_tokens": 0, "output_tokens": 0}


def claude_complete(model: str = "claude-haiku-5-5", concurrency: int = 16) -> Complete:
    """A `Complete` over the Anthropic API (patient simulator and matcher prompts).

    Credentials come from the environment, in the SDK's own order: `ANTHROPIC_API_KEY`, then
    `ANTHROPIC_AUTH_TOKEN` (an OAuth bearer token; short-lived, not refreshed when passed this way), then an
    `ant auth login` profile on disk. Nothing is read from or written to the repo. `temperature` is ignored:
    Claude Haiku 5.5 and Sonnet 5.5 answer 400 to non-default sampling values. Effort is `low`, thinking is
    left at the model default, so replies stay short. Prompts here are a few hundred tokens, under the
    cacheable minimum, so no `cache_control` is set. A semaphore caps concurrent requests; the SDK retries 429.
    """
    import threading

    import anthropic

    client = anthropic.Anthropic(max_retries=6, timeout=120)
    gate = threading.BoundedSemaphore(concurrency)
    lock = threading.Lock()

    def complete(prompt: str, temperature: float, max_tokens: int) -> str:
        with gate:
            r = client.messages.create(
                model=model,
                max_tokens=max(max_tokens, 512),  # room for any thinking before the reply
                output_config={"effort": "low"},
                messages=[{"role": "user", "content": prompt}],
            )
        with lock:
            CLAUDE_CALLS["calls"] += 1
            CLAUDE_CALLS["input_tokens"] += r.usage.input_tokens
            CLAUDE_CALLS["output_tokens"] += r.usage.output_tokens
        return "".join(b.text for b in r.content if b.type == "text")  # empty on a refusal

    return complete


def make_complete(cfg: RunConfig) -> Complete:
    """The patient simulator / matcher for this run, as chosen by `cfg.sim_backend`."""
    if cfg.sim_backend == "anthropic":
        if not any(os.environ.get(k) for k in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")):
            raise SystemExit(
                "sim_backend=anthropic needs the secret ANTHROPIC_API_KEY (or ANTHROPIC_AUTH_TOKEN for an "
                "OAuth token) in the environment"
            )
        return claude_complete(cfg.sim_claude_model, cfg.sim_concurrency)
    if cfg.sim_backend != "vllm":
        raise SystemExit(f"unknown sim_backend {cfg.sim_backend!r}; choose vllm or anthropic")
    return remote_complete(cfg.sim_url)


def sim_roles(cfg: RunConfig, roles: list[str]) -> list[str]:
    """Drop the local simulator server from `roles` when Claude plays the patient."""
    return [r for r in roles if not (r == "sim" and cfg.sim_backend == "anthropic")]


def remote_complete(url: str, model: str = "sim", api_key: str | None = None) -> Complete:
    """A `Complete` over an OpenAI-compatible endpoint (matcher and simulator prompts)."""
    from openai import OpenAI

    client = OpenAI(
        base_url=url, api_key=api_key or os.environ.get("SIM_API_KEY", "x"), timeout=120, max_retries=6
    )

    def complete(prompt: str, temperature: float, max_tokens: int) -> str:
        r = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return r.choices[0].message.content or ""

    return complete


def load_adapter(cfg: RunConfig, name: str, path: str) -> None:
    """Load a LoRA adapter, replacing one of the same name (vLLM answers 400 to a second load)."""
    with contextlib.suppress(urllib.error.HTTPError):  # not loaded yet
        unload_adapter(cfg, name)
    _post(cfg.policy_url, "/load_lora_adapter", {"lora_name": name, "lora_path": str(Path(path).resolve())})


def unload_adapter(cfg: RunConfig, name: str) -> None:
    _post(cfg.policy_url, "/unload_lora_adapter", {"lora_name": name})


def _post(base_url: str, path: str, body: dict[str, str]) -> None:
    req = urllib.request.Request(
        base_url + path, json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    try:
        urllib.request.urlopen(req, timeout=120).read()
    except urllib.error.HTTPError as e:
        raise urllib.error.HTTPError(
            e.url, e.code, f"{e.msg}: {e.read().decode(errors='replace')[:500]}", e.headers, None
        ) from e
