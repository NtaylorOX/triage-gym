"""Build notebooks/kaggle_grpo_trial.ipynb: a self-contained GRPO training notebook for Kaggle 2x T4.

    python notebooks/build_kaggle_notebook.py

The environment, reward and tool-loop code is copied from src/triage_gym into `%%writefile` cells (flat
modules, `triage_gym.` imports rewritten, Inspect-based classes dropped), so the notebook shows and runs
the real code without installing the repo. Only the case YAML files come from an attached dataset.
Re-run this script after changing the source modules, then push the notebook.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent / "src" / "triage_gym"
OUT = Path(__file__).resolve().parent / "kaggle_grpo_trial.ipynb"


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)}


def code(text: str) -> dict:
    return {
        "cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
        "source": text.strip("\n").splitlines(True),
    }  # fmt: skip


def module(name: str, cut_from: str | None = None, header: str = "", drop: tuple[str, ...] = ()) -> str:
    """Source of src/triage_gym/<name>.py as a flat module for the notebook."""
    text = (SRC / name).read_text()
    if cut_from:
        text = text[: text.index(cut_from)].rstrip() + "\n"
    text = re.sub(r"from triage_gym\.(\w+) import", r"from \1 import", text)
    for line in drop:
        text = text.replace(line, "")
    return header + text


def writefile(name: str, body: str) -> dict:
    return code(f"%%writefile /kaggle/working/triage_nb/{name}\n" + body)


PLACEHOLDER = '# The text-protocol prompt of the Inspect task is not used here (tools only).\nAGENT_SYSTEM_PROMPT = ""\n'

TRAIN = '''"""GRPO training of the triage agent: LoRA on Qwen3-1.7B, rollouts from a vLLM server, tool environment."""

import argparse
import random
import time
from pathlib import Path

import yaml  # noqa: F401  (cases.py uses it)
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoTokenizer, TrainerCallback
from trl import GRPOConfig

from cases import load_cases
from rl_tools import parallel_trainer_cls
from sim_client import remote_complete
from trl_env import build_rl_rows, make_env_class, reward_func


def balanced_rows(rows, dispositions, seed):
    """Shuffle, then interleave the four triage levels so every step sees a similar mix."""
    rng = random.Random(seed)
    by = {}
    for r in rows:
        by.setdefault(dispositions[r["case_id"]], []).append(r)
    for v in by.values():
        rng.shuffle(v)
    out = []
    while any(by.values()):
        for k in sorted(by):
            if by[k]:
                out.append(by[k].pop())
    return out


class TimeBudget(TrainerCallback):
    """Stop cleanly (with a checkpoint) once the time budget is used, so the evaluation still runs."""

    def __init__(self, minutes):
        self.start, self.minutes = time.monotonic(), minutes

    def on_step_end(self, args, state, control, **kw):
        if time.monotonic() - self.start > self.minutes * 60:
            print(f"TIME BUDGET reached at step {state.global_step}: saving and stopping", flush=True)
            control.should_save = True
            control.should_training_stop = True
        return control


ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
ap.add_argument("--cases", default="/kaggle/working/cases/train-v5")
ap.add_argument("--out", default="/kaggle/working/out/grpo")
ap.add_argument("--sim-url", default="http://localhost:8001/v1")
ap.add_argument("--rollout-url", default="http://localhost:8000")
ap.add_argument("--steps", type=int, default=20)
ap.add_argument("--save-steps", type=int, default=5)
ap.add_argument("--max-minutes", type=float, default=150)
ap.add_argument("--generations", type=int, default=8)  # rollouts per case (the GRPO group)
ap.add_argument("--prompts-per-step", type=int, default=2)  # cases per optimiser step
ap.add_argument("--max-completion", type=int, default=6144)  # tokens over a whole episode, thinking included
ap.add_argument("--lr", type=float, default=1e-5)
a = ap.parse_args()

cases = load_cases(Path(a.cases))
rows = build_rl_rows(cases, max_questions=11, prompt="zero_shot", seed=0)
rows = balanced_rows(rows, {c.id: c.disposition.value for c in cases}, seed=0)
print(f"{len(rows)} training rows from {a.cases}", flush=True)

complete = remote_complete(a.sim_url, "x", "sim")  # frozen Qwen3-1.7B: patient simulator and fact matcher
complete("Reply with the word ok.", 0.0, 5)  # fail now if the simulator server is not reachable

trainer = parallel_trainer_cls()(
    model=a.model,
    processing_class=AutoTokenizer.from_pretrained(a.model),
    reward_funcs=reward_func,  # reads the reward each episode accumulated (scoring.py)
    train_dataset=Dataset.from_list(rows),
    environment_factory=make_env_class(cases, complete),  # the `ask` / `dispose` tools
    peft_config=LoraConfig(r=16, lora_alpha=32, target_modules="all-linear", task_type="CAUSAL_LM"),
    callbacks=[TimeBudget(a.max_minutes)],
    args=GRPOConfig(
        output_dir=a.out,
        max_steps=a.steps,
        save_steps=a.save_steps,
        per_device_train_batch_size=1,  # one sequence per forward pass; the rest is gradient accumulation
        gradient_accumulation_steps=a.generations * a.prompts_per_step,
        num_generations=a.generations,
        max_completion_length=a.max_completion,
        learning_rate=a.lr,
        beta=0.0,  # no KL penalty to the base model (common recent GRPO practice)
        use_vllm=True,
        vllm_mode="server",  # rollouts are generated by `trl vllm-serve` on the other GPU
        vllm_server_base_url=a.rollout_url,
        mask_truncated_completions=True,  # episodes cut off by the length cap get no gradient
        chat_template_kwargs={"enable_thinking": True},  # the AGENT thinks before each tool call
        model_init_kwargs={"attn_implementation": "sdpa", "dtype": "float16"}, # fp16 base weights (same dtype as the rollout server) ...
        fp16=True,  # ... LoRA adapters stay fp32 under fp16 autocast, because T4 has no bfloat16
        gradient_checkpointing=True,
        log_completions=True,
        logging_steps=1,
        seed=0,
        report_to="none",
    ),
)
trainer.train()
trainer.save_model(a.out + "/final")
'''

SIM_CLIENT = '''"""A `complete(prompt, temperature, max_tokens)` function backed by an OpenAI-compatible vLLM server."""

from openai import OpenAI


def remote_complete(base_url, api_key, model):
    client = OpenAI(base_url=base_url, api_key=api_key, timeout=120, max_retries=6)

    def complete(prompt, temperature, max_tokens):
        r = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return r.choices[0].message.content or ""

    return complete
'''


def eval_source() -> str:
    text = (SRC / "gpu" / "kaggle_eval.py").read_text()
    text = re.sub(r"from triage_gym\.(\w+) import", r"from \1 import", text)
    text = text.replace("from triage_gym.rl import remote_complete", "from sim_client import remote_complete")
    text = text.replace("    from rl import remote_complete", "    from sim_client import remote_complete")
    return text


cells = [
    md("""
# Triage agent: GRPO reinforcement-learning trial on Kaggle (2x T4)

**What this does.** A small language model (Qwen3-1.7B) plays a triage nurse. It talks to a *simulated patient*
and must (1) ask good questions, then (2) decide a triage level: `emergency`, `urgent`, `routine` or `self_care`.
GRPO (a reinforcement-learning method) trains it with a reward: right level, red-flag symptoms found, few questions.
Finally we score the base model vs the trained one on **dev cases whose conditions are not in the training set**.

**Before you run** (right sidebar): *Accelerator* = **GPU T4 x2**, *Internet* = **On**, and the dataset
**triage-gym-cases** attached under *Input*. Then *Run all*, or go cell by cell.

**How the two GPUs are used.** GPU 1 hosts two vLLM servers: the *rollout server* (generates the agent's episodes,
weights updated after each step) and the frozen *simulator* (plays the patient and decides which hidden facts a question
unlocks; its thinking is OFF, it only has to answer briefly). GPU 0 runs the trainer.

**Libraries:** Hugging Face `transformers` + `trl` (GRPOTrainer) + `peft` (LoRA), `vllm` for fast generation.

**Honest caveats.** The simulator here is a 1.7B model, far weaker than the 30B one in the main design, so rewards are
noisy. A 20-step run is a *trial*, not a result. Research artefact, **not medical advice**; all cases are synthetic.
"""),
    md("## 0. Settings and GPU check"),
    code("""
import os
SMOKE = True                      # True: 2 training steps (checks it all runs). False: the 20-step trial.
MODEL = "Qwen/Qwen3-1.7B"         # policy being trained AND frozen simulator (public weights)
STEPS = 2 if SMOKE else 20        # optimiser steps
EPISODES_PER_STEP = 2 * 8         # 2 cases x 8 rollouts each
N_EVAL = 8 if SMOKE else 80       # dev cases for the before/after comparison
MAX_COMPLETION = 4096 if SMOKE else 6144   # tokens per episode incl. thinking. If training runs out of GPU memory, lower it.
MAX_MINUTES = 40 if SMOKE else 180
CODE = "/kaggle/working/triage_nb"     # the modules written below
OUT = "/kaggle/working/out"
os.makedirs(CODE, exist_ok=True); os.makedirs(OUT + "/logs", exist_ok=True)
os.environ["CODE"] = CODE
!nvidia-smi -L

# Fail early, with a clear message, if the session lacks two GPUs or internet.
import subprocess, socket
n_gpu = subprocess.run("nvidia-smi -L | wc -l", shell=True, capture_output=True, text=True).stdout.strip()
assert n_gpu == "2", f"Found {n_gpu} GPUs. Session options (right sidebar) > Accelerator > GPU T4 x2, then restart."
try:
    socket.gethostbyname("pypi.org")
except OSError:
    raise SystemExit("No internet. Session options (right sidebar) > Internet > On (needs a phone-verified account), then restart the session.")
print("2 GPUs and internet OK")
"""),
    md(
        "## 1. Case data (the only thing attached as a dataset)\n82 training conditions (1,148 cases) and 16 dev conditions (160 cases) as YAML. Each case is a patient story with hidden facts, red flags and the correct triage level."
    ),
    code("""
import glob, os, shutil, zipfile
# Kaggle may hand the dataset over as a zip or already unzipped, nested under /kaggle/input/... in different ways.
for z in glob.glob("/kaggle/input/**/cases.zip", recursive=True):
    zipfile.ZipFile(z).extractall("/kaggle/working")
for split in ("train-v5", "dev-v5"):
    if not glob.glob(f"/kaggle/working/cases/{split}/*.yaml"):
        src = [d for d in glob.glob(f"/kaggle/input/**/{split}", recursive=True) if os.path.isdir(d)]
        if src:
            shutil.copytree(src[0], f"/kaggle/working/cases/{split}", dirs_exist_ok=True)
n_train = len(glob.glob("/kaggle/working/cases/train-v5/*.yaml"))
n_dev = len(glob.glob("/kaggle/working/cases/dev-v5/*.yaml"))
print(n_train, "train cases;", n_dev, "dev cases")
assert n_train and n_dev, f"case data not found. Attach the dataset triage-gym-cases (Input panel). /kaggle/input has: {os.listdir('/kaggle/input') if os.path.exists('/kaggle/input') else 'nothing'}"
"""),
    md(
        "## 2. Install the training stack into a fresh environment (about 10 minutes)\nVersions are pinned and saved to `out/versions.txt`. Kaggle's own Python 3.13 is left alone."
    ),
    code("""
import subprocess, sys, time, signal, urllib.request, json

def sh(cmd, env=None):
    # run a shell command and stream its output line by line, so you can watch progress
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         env={**os.environ, **(env or {})})
    for line in p.stdout:
        print(line.rstrip()[:300], flush=True)
    if p.wait(): raise RuntimeError(f"failed: {cmd}")

PY = "/tmp/venv/bin/python"
PINS = "vllm==0.31.0 trl==1.16.0 'transformers<5.18' peft==0.21.2 accelerate==1.15.0 datasets openai pydantic pyyaml pip"
sh("pip install -q uv && uv venv /tmp/venv --python 3.12 -q")
sh(f"uv pip install -q --python {PY} {PINS}")
sh(f"{PY} -m pip freeze > {OUT}/versions.txt; head -50 {OUT}/versions.txt | tr '\\\\n' ' '")
"""),
    md(
        "## 3. The patient case format\nA `Case` has an opening message, hidden facts (some are red flags) and the correct level(s). The agent only learns a hidden fact by asking about its topic."
    ),
    writefile("cases.py", module("cases.py")),
    md(
        "## 4. Simulated patients\n`personas.py`: how the patient talks (plain, anxious, relative speaking...). Training uses the `plain` persona."
    ),
    writefile("personas.py", module("personas.py")),
    md(
        "## 5. The fact matcher and the patient simulator\nTwo LLM calls per question. The **matcher** decides which hidden facts the question unlocks (this sets the reward, so it is kept separate); the **simulator** says them in the patient's voice. Both run on the frozen model."
    ),
    writefile(
        "matcher.py",
        module(
            "matcher.py",
            cut_from="class LLMMatcher",
            drop=("from inspect_ai.model import GenerateConfig, Model, get_model\n\n",),
        ),
    ),
    writefile(
        "simulator.py",
        module(
            "simulator.py",
            cut_from="class LLMSimulator",
            drop=("from inspect_ai.model import GenerateConfig, Model, get_model\n\n",),
        ),
    ),
    writefile("perturb.py", module("perturb.py")),
    md(
        "## 6. The agent's instructions\nThe system prompt tells the model to use the `ask` and `dispose` tools. We never force a tool call; the model decides each turn."
    ),
    writefile(
        "prompts.py",
        module("prompts.py", drop=("from actions import AGENT_SYSTEM_PROMPT\n",), header="").replace(
            'CHECKLIST = """', PLACEHOLDER + '\nCHECKLIST = """', 1
        ),
    ),
    md("""
## 7. The reward function
Per episode: **+1** correct level (or -0.5 / -1 for over-triage, -1 / -2 for under-triage, a missed emergency is -2),
**+0.5 x share of red-flag facts found**, **-0.03 per question**, and **-2** if no valid decision is made.
Scoring is pure and deterministic.
"""),
    writefile("scoring.py", module("scoring.py")),
    md(
        "## 8. One episode as a state machine\n`TriageEpisode` runs matcher + simulator for each question, tracks the fact ledger and the decision, and produces the score."
    ),
    writefile("episode.py", module("episode.py")),
    writefile("sim_client.py", SIM_CLIENT),
    md(
        "## 9. The environment as TRL tools\nTRL turns the public methods `ask` and `dispose` into tools. `reward_func` returns the score each episode accumulated."
    ),
    writefile("trl_env.py", module("trl_env.py")),
    md(
        "## 10. The rollout loop\nTRL runs tool calls one episode at a time, but each `ask` makes two network LLM calls. This patch runs all calls of one round in a thread pool (it asserts TRL's exact source, so a different TRL version fails loudly)."
    ),
    writefile("rl_tools.py", module("rl_tools.py")),
    md("""
## 11. The GRPO training script
- **GRPO:** for each case the agent plays 8 episodes; each episode's reward is compared with the group's average, and good-vs-bad
  behaviour is reinforced. No separate value model.
- **LoRA:** only small adapter matrices are trained (rank 16), so it fits in 15 GB.
- **Server mode:** `trl vllm-serve` on GPU 1 generates the episodes with the current weights; the trainer on GPU 0 pushes updated weights after each step.
- **The agent thinks** (Qwen3 thinking mode is ON) before each tool call, so episodes are several thousand tokens long. The simulator's thinking is off.
- **T4 specifics:** no bf16, so fp16 base weights (must match the rollout server's dtype for the weight sync) with fp32 LoRA adapters and fp16 autocast; one sequence per forward pass; gradient checkpointing.
"""),
    writefile("train_grpo.py", TRAIN),
    md(
        "## 12. Evaluation script\nPlays dev cases with the tool protocol (`tool_choice` on auto) against the simulator and prints reward, share correct, under- and over-triage, red-flag recall and questions asked. The same cases are used for every model."
    ),
    writefile("kaggle_eval.py", eval_source()),
    md("## 13. Helpers to start and stop the vLLM servers"),
    code("""
procs = []
SIM_PORT, POLICY_PORT = 8001, 8000

def start(cmd, log, gpu):
    print("start:", " ".join(cmd))
    p = subprocess.Popen(cmd, stdout=open(f"{OUT}/logs/{log}", "ab"), stderr=subprocess.STDOUT, start_new_session=True,
                         env={**os.environ, "CUDA_VISIBLE_DEVICES": gpu, "VLLM_USE_FLASHINFER_SAMPLER": "0", "TOKENIZERS_PARALLELISM": "false"})
    procs.append(p); return p

def show_log(name, n=30):
    print(f"--- last lines of {name}")
    print("".join(open(f"{OUT}/logs/{name}", errors="replace").readlines()[-n:]))

def wait_http(url, p, log, timeout=1500):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if p.poll() is not None:
            show_log(log); raise RuntimeError(f"server exited early, see {OUT}/logs/{log}")
        try:
            if urllib.request.urlopen(url, timeout=5).status == 200: return
        except Exception: time.sleep(10)
        if int(time.time() - t0) % 60 < 10: print(f"waiting for {url} ({int(time.time() - t0)}s)", flush=True)
    show_log(log); raise TimeoutError(url)

def stop_all():
    for p in procs:
        if p.poll() is None: os.killpg(p.pid, signal.SIGTERM)
    for p in procs:
        try: p.wait(60)
        except subprocess.TimeoutExpired: os.killpg(p.pid, signal.SIGKILL)
    procs.clear(); time.sleep(10)

def start_simulator(mem=0.30):
    \"\"\"Frozen base model on GPU 1: plays the patient and matches questions to hidden facts.\"\"\"
    p = start([PY, "-m", "vllm.entrypoints.openai.api_server", "--model", MODEL, "--served-model-name", "sim",
               "--dtype", "float16", "--port", str(SIM_PORT), "--max-model-len", "4096",
               "--gpu-memory-utilization", str(mem), "--enforce-eager", "--max-num-seqs", "32",
               "--default-chat-template-kwargs", '{"enable_thinking": false}'], "sim-server.log", "1")
    wait_http(f"http://localhost:{SIM_PORT}/v1/models", p, "sim-server.log")
"""),
    md(
        "## 14. Evaluate: base model vs (later) the trained model\nThe agent being scored is served on GPU 0 (with the LoRA adapter as a second model name when we have one); the simulator is on GPU 1."
    ),
    code("""
def evaluate(tag, n, adapter=None):
    start_simulator(0.30)
    cmd = [PY, "-m", "vllm.entrypoints.openai.api_server", "--model", MODEL, "--served-model-name", "base",
           "--dtype", "float16", "--port", str(POLICY_PORT), "--max-model-len", "12288", "--gpu-memory-utilization", "0.85",
           "--enforce-eager", "--max-num-seqs", "32", "--enable-auto-tool-choice", "--tool-call-parser", "hermes", "--reasoning-parser", "qwen3"]
    if adapter: cmd += ["--enable-lora", "--max-lora-rank", "16", "--lora-modules", f"tuned={adapter}"]
    p = start(cmd, f"eval-{tag}-policy.log", "0")
    try:
        wait_http(f"http://localhost:{POLICY_PORT}/v1/models", p, f"eval-{tag}-policy.log")
        for model in (["base", "tuned"] if adapter else ["base"]):
            sh(f"cd {CODE} && {PY} kaggle_eval.py --policy-url http://localhost:{POLICY_PORT}/v1 --policy-model {model} "
               f"--sim-url http://localhost:{SIM_PORT}/v1 --sim-model sim --cases /kaggle/working/cases/dev-v5 "
               f"--n {n} --out {OUT}/eval-{tag}-{model}.json")
    finally:
        stop_all()
"""),
    md(
        "### 14a. Pre-flight (8 dev cases, base model)\nChecks the servers, the tool loop and the simulator work before spending time on training. The last lines show the summary."
    ),
    code("evaluate('preflight', 8)"),
    md("""
## 15. Train
Starts the simulator and the rollout server on GPU 1, then the trainer on GPU 0. The log is in `out/logs/train.log`
(the cell prints its tail). Each step is: play 16 episodes, score them, one GRPO update, sync weights.
"""),
    code("""
start_simulator(0.28)   # GPU 1 is shared: simulator 28% + rollout server 42%, leaving room for the weight-sync buffers
roll = start([PY, "-m", "trl.scripts.vllm_serve", "--model", MODEL, "--dtype", "float16", "--port", str(POLICY_PORT),
              "--gpu_memory_utilization", "0.42", "--max_model_len", "10240", "--enforce_eager", "True"],
             "train-rollout-server.log", "1")
wait_http(f"http://localhost:{POLICY_PORT}/health/", roll, "train-rollout-server.log")
try:
    sh(f"cd {CODE} && PYTHONPATH={CODE} {PY} train_grpo.py --model {MODEL} --steps {STEPS} --save-steps {max(1, STEPS // 4)} "
       f"--max-minutes {MAX_MINUTES} --max-completion {MAX_COMPLETION} --out /kaggle/working/out/grpo",
       env={"CUDA_VISIBLE_DEVICES": "0", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "TOKENIZERS_PARALLELISM": "false"})
except Exception:
    show_log("train-rollout-server.log"); show_log("sim-server.log"); raise
finally:
    stop_all()
"""),
    md("## 16. Score the trained model against the base model on the same dev cases"),
    code("""
ckpts = sorted(glob.glob(f"{OUT}/grpo/checkpoint-*"), key=lambda p: int(p.rsplit('-', 1)[1]))
adapter = ckpts[-1]
print("adapter:", adapter)
evaluate('final', N_EVAL, adapter)
"""),
    md("## 17. Results: dev scores and the training reward curve"),
    code("""
for f in sorted(glob.glob(f"{OUT}/eval-final-*.json")):
    print(f.split("/")[-1], json.load(open(f))["summary"])
state = json.load(open(f"{adapter}/trainer_state.json"))
for row in state["log_history"]:
    if "reward" in row:
        print({k: round(row[k], 3) for k in ("step", "reward", "reward_std", "completions/mean_length", "completions/clipped_ratio") if k in row})
"""),
]

nb = {
    "cells": cells,
    "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
    "nbformat": 4,
    "nbformat_minor": 5,
}
OUT.write_text(json.dumps(nb, indent=1))
print(f"wrote {OUT} with {len(cells)} cells")
