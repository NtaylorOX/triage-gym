"""Build notebooks/kaggle_grpo_single_process.ipynb: a single-process GRPO training notebook for Kaggle 2x T4.

    python notebooks/build_kaggle_single_process.py

Plain TRL `GRPOTrainer` with vLLM running inside the notebook process (colocate mode) on GPU 0, LoRA, the
triage environment as TRL tools. The environment, reward and episode code is copied from src/triage_gym into
ordinary cells (imports of `triage_gym.*` removed, Inspect-based classes dropped), so the notebook needs no
installed repo and writes no modules. Only the case YAML files come from an attached dataset.
Re-run this script after changing the source modules, then push the notebook.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent / "src" / "triage_gym"


def src_file(name: str) -> Path:
    """`name` lives in one of the subpackages since the repo was modularised (core, envs, ...)."""
    hits = [p for p in SRC.rglob(name) if "runkit" not in p.parts]
    assert len(hits) == 1, f"expected one {name} under {SRC}, found {hits}"
    return hits[0]
OUT = Path(__file__).resolve().parent / "kaggle_grpo_single_process.ipynb"


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)}


def code(text: str) -> dict:
    return {
        "cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
        "source": text.strip("\n").splitlines(True),
    }  # fmt: skip


def module(name: str, cut_from: str | None = None) -> str:
    """Source of src/triage_gym/<name> as a notebook cell (cross-module and Inspect imports removed)."""
    text = src_file(name).read_text()
    if cut_from:
        text = text[: text.index(cut_from)].rstrip() + "\n"
    text = re.sub(r"^from triage_gym\.[\w.]+ import .*\n", "", text, flags=re.M)
    text = re.sub(r"^from inspect_ai\.\S+ import .*\n", "", text, flags=re.M)
    if name != "cases.py":  # the only module whose annotations need postponed evaluation (self-referencing)
        text = text.replace("from __future__ import annotations\n\n", "")
    return text


def mod_cell(name: str, cut_from: str | None = None) -> dict:
    return code(module(name, cut_from))


PLACEHOLDER_PROMPT = '# The text-protocol prompt of the Inspect task is not used here (tools only).\nAGENT_SYSTEM_PROMPT = ""\n\n'

cells = [
    md("""
# Triage agent: GRPO reinforcement-learning trial on Kaggle (2x T4), one notebook, one process

**What this does.** A small language model (Qwen3-1.7B) plays a triage nurse. It talks to a *simulated patient* and
must ask good questions, then decide a triage level: `emergency`, `urgent`, `routine` or `self_care`. GRPO (a
reinforcement-learning method) trains it with a reward: right level, red-flag symptoms found, few questions.
We then score base vs trained on **dev cases whose conditions are not in the training set**.

**Before you run** (right sidebar, Session options): *Accelerator* = **GPU T4 x2**, *Internet* = **On**, and the
dataset **triage-gym-cases** attached under *Input*. Then *Run all*, or go cell by cell. Setting `SMOKE = False`
in the first cell gives the real 20-step trial.

**How the two GPUs are used.** GPU 0: the trainer *and* the policy's rollout generation (vLLM inside this same
process, "colocate" mode, memory freed while the optimiser runs). GPU 1: a frozen copy of the model that plays the
patient (one `vllm serve` process, the only background process here). It has to be a separate frozen copy because the
policy's weights change during training.

**Libraries:** `transformers` + `trl` (GRPOTrainer) + `peft` (LoRA) + `vllm`, all installed by one pip cell.

**Honest caveats.** The simulator is a 1.7B model, far weaker than the 30B one in the main design, so rewards are
noisy. A 20-step run is a *trial*, not a result. Research artefact, **not medical advice**; all cases are synthetic.
"""),
    md("## 0. Settings and session checks (no torch import yet, so the install below can replace it)"),
    code("""
import os, subprocess, socket
SMOKE = True                       # True: 2 training steps (checks it all runs). False: the 20-step trial.
MODEL = "Qwen/Qwen3-1.7B"          # the policy being trained AND the frozen simulator (public weights)
STEPS = 2 if SMOKE else 20         # optimiser steps
N_EVAL = 8 if SMOKE else 80        # dev cases for the before/after comparison
MAX_COMPLETION = 4096              # tokens per episode incl. thinking; lower it if training runs out of GPU memory
TRACKER = "mlflow"                 # live tracker besides the TensorBoard files: "mlflow" | "wandb" | "tensorboard" (files only)
EVAL_EVERY = 1 if SMOKE else 4     # dev-eval a checkpoint every this many steps (early stopping)
EARLY_N = 4 if SMOKE else 24      # dev cases used for that early-stopping eval (kept apart from the final eval)
PATIENCE = 3                       # stop after this many dev evals without improvement
OUT = "/kaggle/working/out"
os.makedirs(OUT, exist_ok=True)

print(subprocess.run("nvidia-smi -L", shell=True, capture_output=True, text=True).stdout)
n_gpu = subprocess.run("nvidia-smi -L | wc -l", shell=True, capture_output=True, text=True).stdout.strip()
assert n_gpu == "2", f"Found {n_gpu} GPUs. Session options > Accelerator > GPU T4 x2, then restart."
try:
    socket.gethostbyname("pypi.org")
except OSError:
    raise SystemExit("No internet. Session options > Internet > On (needs a phone-verified account), then restart.")
print("2 GPUs and internet OK")
os.environ["CUDA_VISIBLE_DEVICES"] = "0"   # this process (trainer + its vLLM) uses GPU 0 only; the servers below are started on GPU 1 explicitly
"""),
    md("## 1. Install the training stack (about 10 minutes)\nPinned versions that work together: TRL 1.16 supports vLLM up to 0.31 and transformers below 5.18. This replaces Kaggle's preinstalled torch, which is why nothing imports torch before this cell."),
    code("""
EXTRA = {"mlflow": "mlflow", "wandb": "wandb"}.get(TRACKER, "")
!pip install -q "vllm==0.31.0" "trl==1.16.0" "transformers<5.18" "peft==0.21.2" "accelerate==1.15.0" datasets openai {EXTRA}
!pip uninstall -y -q torchao   # Kaggle ships an old torchao that peft 0.21 rejects; we do not use it
!pip freeze > /kaggle/working/out/versions.txt
!grep -i -E "^(vllm|trl|transformers|peft|torch|accelerate)==" /kaggle/working/out/versions.txt
"""),
    md("""
## 1b. Tracking with MLflow
Every step's metrics (reward, reward spread, loss, length) and every dev evaluation (`dev/reward` ...) are logged to **MLflow**, along with the config, package versions, final eval and the best adapter.
By default it logs to a local database `out/mlflow.db` plus `out/mlartifacts`, both saved with the notebook output: download them and run `mlflow ui --backend-store-uri sqlite:///mlflow.db` on your machine.
To watch a run live on your own MLflow server, add a Kaggle secret `MLFLOW_TRACKING_URI` (Add-ons > Secrets, attach it to this notebook; plus `MLFLOW_TRACKING_USERNAME` / `MLFLOW_TRACKING_PASSWORD` if the server needs them).
TensorBoard files are also written to `out/tensorboard`. Set `TRACKER = "wandb"` for Weights & Biases instead (`WANDB_API_KEY` secret; untested).
"""),
    code("""
REPORT_TO = ["tensorboard"]
RUN_NAME = f"triage-grpo-{'smoke' if SMOKE else 'trial'}"
if TRACKER == "mlflow":
    import mlflow
    from kaggle_secrets import UserSecretsClient
    secrets = UserSecretsClient()
    for n in ("MLFLOW_TRACKING_URI", "MLFLOW_TRACKING_USERNAME", "MLFLOW_TRACKING_PASSWORD"):
        try: os.environ[n] = secrets.get_secret(n)
        except Exception: pass
    uri = os.environ.get("MLFLOW_TRACKING_URI") or f"sqlite:///{OUT}/mlflow.db"   # local database file (MLflow no longer supports plain folders)
    mlflow.set_tracking_uri(uri)
    if mlflow.get_experiment_by_name("triage-grpo") is None:
        mlflow.create_experiment("triage-grpo", artifact_location=f"{OUT}/mlartifacts")
    mlflow.set_experiment("triage-grpo")
    print("MLflow tracking to:", uri)
    mlflow.start_run(run_name=RUN_NAME)          # we own the run, so we can add the config, eval and artifacts to it
    mlflow.log_params({"model": MODEL, "smoke": SMOKE, "steps": STEPS, "max_completion": MAX_COMPLETION, "n_eval": N_EVAL,
                       "eval_every": EVAL_EVERY, "early_n": EARLY_N, "patience": PATIENCE})
    mlflow.log_artifact(f"{OUT}/versions.txt")
    REPORT_TO.append("mlflow")
elif TRACKER == "wandb":
    from kaggle_secrets import UserSecretsClient
    secrets = UserSecretsClient()
    for n in ("WANDB_API_KEY", "WANDB_PROJECT"):
        try: os.environ[n] = secrets.get_secret(n)
        except Exception: print("secret not set:", n)
    REPORT_TO.append("wandb")
print("reporting to:", REPORT_TO)
"""),
    md("## 2. Case data (the only attached dataset)\n82 training conditions (1,148 cases) and 16 dev conditions (160 cases) as YAML. Each case is a patient story with hidden facts, red flags and the correct triage level."),
    code("""
import glob, shutil, zipfile
from pathlib import Path
CASES = Path("/kaggle/working/cases")
for z in glob.glob("/kaggle/input/**/cases.zip", recursive=True):
    zipfile.ZipFile(z).extractall("/kaggle/working")
for split in ("train-v5", "dev-v5"):
    if not glob.glob(f"{CASES}/{split}/*.yaml"):
        src = [d for d in glob.glob(f"/kaggle/input/**/{split}", recursive=True) if os.path.isdir(d)]
        if src:
            shutil.copytree(src[0], CASES / split, dirs_exist_ok=True)
n_train, n_dev = len(glob.glob(f"{CASES}/train-v5/*.yaml")), len(glob.glob(f"{CASES}/dev-v5/*.yaml"))
print(n_train, "train cases;", n_dev, "dev cases")
assert n_train and n_dev, f"case data not found; attach the dataset triage-gym-cases. /kaggle/input: {os.listdir('/kaggle/input')}"
"""),
    md("## 3. The patient case format\nA `Case` has an opening message, hidden facts (some are red flags) and the correct level(s). The agent learns a hidden fact only by asking about its topic."),
    mod_cell("cases.py"),
    md("## 4. Simulated patients\nHow the patient talks (plain, anxious, a relative speaking...). Training uses the `plain` persona."),
    mod_cell("personas.py"),
    md("## 5. The fact matcher and the patient simulator\nTwo LLM calls per question. The **matcher** decides which hidden facts the question unlocks (this sets the reward, so it is kept separate); the **simulator** says them in the patient's voice. Both run on the frozen model on GPU 1."),
    mod_cell("matcher.py", cut_from="class LLMMatcher"),
    mod_cell("simulator.py", cut_from="class LLMSimulator"),
    mod_cell("perturb.py"),
    md("## 6. The agent's instructions\nThe system prompt tells the model to use the `ask` and `dispose` tools. We never force a tool call: the model decides each turn."),
    code(PLACEHOLDER_PROMPT + module("prompts.py")),
    md("""
## 7. The reward function
Per episode: **+1** for the correct level (over-triage costs -0.5 or -1, under-triage -1 or -2, a missed emergency -2),
**+0.5 x the share of red-flag facts found**, **-0.03 per question**, and **-2** if no valid decision is made.
Scoring is pure and deterministic.
"""),
    mod_cell("scoring.py"),
    md("## 8. One episode as a state machine\n`TriageEpisode` runs matcher + simulator for each question, tracks the fact ledger and the decision, and scores it."),
    mod_cell("episode.py"),
    md("## 9. Start the simulator on GPU 1\nA frozen Qwen3-1.7B served by vLLM (thinking off: the patient only has to answer briefly). `complete(prompt, temperature, max_tokens)` is how the environment calls it."),
    code("""
import sys, time, urllib.request
from openai import OpenAI

sim_log = open(f"{OUT}/sim-server.log", "wb")
sim_proc = subprocess.Popen(
    [sys.executable, "-m", "vllm.entrypoints.openai.api_server", "--model", MODEL, "--served-model-name", "sim",
     "--dtype", "float16", "--port", "8001", "--max-model-len", "4096", "--gpu-memory-utilization", "0.35",
     "--enforce-eager", "--max-num-seqs", "64", "--default-chat-template-kwargs", '{"enable_thinking": false}'],
    stdout=sim_log, stderr=subprocess.STDOUT, start_new_session=True,
    env={**os.environ, "CUDA_VISIBLE_DEVICES": "1", "VLLM_USE_FLASHINFER_SAMPLER": "0"})

t0 = time.time()
while True:
    if sim_proc.poll() is not None:
        raise RuntimeError("simulator server exited; see " + OUT + "/sim-server.log\\n" + open(f"{OUT}/sim-server.log").read()[-2000:])
    try:
        if urllib.request.urlopen("http://localhost:8001/v1/models", timeout=5).status == 200: break
    except Exception:
        time.sleep(10)
    if time.time() - t0 > 1200: raise TimeoutError("simulator server did not start")
print(f"simulator ready after {time.time() - t0:.0f}s")

_client = OpenAI(base_url="http://localhost:8001/v1", api_key="x", timeout=120, max_retries=6)
def complete(prompt, temperature, max_tokens):
    r = _client.chat.completions.create(model="sim", messages=[{"role": "user", "content": prompt}],
                                        temperature=temperature, max_tokens=max_tokens)
    return r.choices[0].message.content or ""
"""),
    md("### Pre-flight: a scripted episode against the simulator\nChecks matcher, simulator and reward work before any training. A good first question should unlock facts and the score should be sensible."),
    code("""
case = load_cases(CASES / "dev-v5")[0]
ep = TriageEpisode(case, complete)
print("OPENING:", ep.opening[:200])
for q in ["When did this start and how bad is it?", "Do you have any other symptoms, like chest pain or trouble breathing?"]:
    print("Q:", q, "\\nA:", ep.ask(q))
ep.dispose("urgent", "see someone today")
print("revealed facts:", ep.revealed, "| gold:", case.disposition.value, "| score:", ep.score())
"""),
    md("""
## 9b. A policy server on GPU 1 for dev evaluations
A second vLLM server holds the **base model** and can load LoRA adapters while running. During training the callback below sends it each new adapter and plays dev cases (never training cases, and never the held-out set); after training it plays base vs the best adapter. Same protocol as training: `ask`/`dispose` tools, tool choice on auto, thinking on. The trainer's own vLLM cannot do this because it is busy and holds the memory on GPU 0.
"""),
    code("""
import json, math, random, urllib.request
from concurrent.futures import ThreadPoolExecutor

pol_log = open(f"{OUT}/policy-server.log", "wb")
pol_proc = subprocess.Popen(
    [sys.executable, "-m", "vllm.entrypoints.openai.api_server", "--model", MODEL, "--served-model-name", "base",
     "--dtype", "float16", "--port", "8002", "--max-model-len", "8192", "--gpu-memory-utilization", "0.5",
     "--enforce-eager", "--max-num-seqs", "32", "--enable-lora", "--max-lora-rank", "16",
     "--enable-auto-tool-choice", "--tool-call-parser", "hermes", "--reasoning-parser", "qwen3"],
    stdout=pol_log, stderr=subprocess.STDOUT, start_new_session=True,
    env={**os.environ, "CUDA_VISIBLE_DEVICES": "1", "VLLM_USE_FLASHINFER_SAMPLER": "0", "VLLM_ALLOW_RUNTIME_LORA_UPDATING": "True"})
t0 = time.time()
while True:
    if pol_proc.poll() is not None:
        raise RuntimeError("policy server exited; see " + OUT + "/policy-server.log\\n" + open(f"{OUT}/policy-server.log").read()[-2000:])
    try:
        if urllib.request.urlopen("http://localhost:8002/v1/models", timeout=5).status == 200: break
    except Exception:
        time.sleep(10)
    if time.time() - t0 > 1200: raise TimeoutError("policy server did not start")
print(f"policy server ready after {time.time() - t0:.0f}s")
policy = OpenAI(base_url="http://localhost:8002/v1", api_key="x", timeout=600, max_retries=2)

def _post(path, body):
    req = urllib.request.Request("http://localhost:8002" + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=120).read()
def load_adapter(name, path): _post("/v1/load_lora_adapter", {"lora_name": name, "lora_path": path})
def unload_adapter(name): _post("/v1/unload_lora_adapter", {"lora_name": name})

TOOLS = [
    {"type": "function", "function": {"name": "ask", "description": "Ask the patient one question.",
        "parameters": {"type": "object", "properties": {"question": {"type": "string", "description": "The question to put to the patient."}}, "required": ["question"]}}},
    {"type": "function", "function": {"name": "dispose", "description": "Give the final triage decision. Call this once, when you are ready to decide.",
        "parameters": {"type": "object", "properties": {
            "level": {"type": "string", "description": "One of emergency, urgent, routine, self_care."},
            "advice": {"type": "string", "description": "What to do now, and which warning signs mean seeking help sooner."}}, "required": ["level", "advice"]}}},
]

def stratified_sample(cases, n, seed=0):
    # n cases spread evenly over the four levels; fixed by the seed so every model sees the same ones
    rng, by = random.Random(seed), {}
    for c in cases:
        by.setdefault(c.disposition.value, []).append(c)
    for v in by.values():
        rng.shuffle(v)
    out = []
    while len(out) < min(n, len(cases)):
        for k in sorted(by):
            if by[k] and len(out) < n: out.append(by[k].pop())
    return out

def run_episode(model, case, max_turns=14, seed=0):
    ep = TriageEpisode(case, complete, seed=seed)
    msgs = [{"role": "system", "content": tool_prompt(ep.max_questions, "zero_shot")},
            {"role": "user", "content": first_message(case, "original", "free_text", seed)}]
    for _ in range(max_turns):
        try:
            r = policy.chat.completions.create(model=model, messages=msgs, tools=TOOLS, temperature=0.7, max_tokens=3000,
                                               extra_body={"chat_template_kwargs": {"enable_thinking": True}})
        except Exception as e:                                          # e.g. context overflow: the episode ends undecided
            print("eval episode stopped:", str(e)[:120]); break
        m = r.choices[0].message
        calls = m.tool_calls or []
        msgs.append({"role": "assistant", "content": m.content or "", **({"tool_calls": [c.model_dump() for c in calls]} if calls else {})})
        if not calls: break
        for c in calls:
            try:
                a = json.loads(c.function.arguments)
                if c.function.name == "ask": out = ep.ask(str(a["question"]))
                elif c.function.name == "dispose": ep.dispose(str(a["level"]), str(a.get("advice", ""))); out = "Decision recorded."
                else: out = "Unknown tool."
            except (EpisodeOver, ValueError, KeyError, TypeError) as e:
                out = f"Error: {e}"
            msgs.append({"role": "tool", "tool_call_id": c.id, "content": out})
        if ep.done: break
    s = ep.score()
    return {"case": case.id, "truth": case.disposition.value, "given": ep.disposition.value if ep.disposition else None,
            "error": s.error, "reward": s.reward, "red_flag_recall": s.red_flag_recall, "questions": s.n_questions}

def evaluate(model, cases):
    with ThreadPoolExecutor(16) as pool:
        return list(pool.map(lambda c: run_episode(model, c), cases))

def summarise(rows):
    n, rewards = len(rows), [r["reward"] for r in rows]
    mean = sum(rewards) / n
    se = math.sqrt(sum((x - mean) ** 2 for x in rewards) / max(n - 1, 1) / n)
    frac = lambda k: round(sum(r["error"] == k for r in rows) / n, 3)
    return {"n": n, "reward": round(mean, 3), "reward_se": round(se, 3), "correct": frac("correct"), "under": frac("under"),
            "over": frac("over"), "no_decision": frac("none"), "red_flag_recall": round(sum(r["red_flag_recall"] for r in rows) / n, 3),
            "questions": round(sum(r["questions"] for r in rows) / n, 2)}

# two disjoint slices of the dev set: one steers early stopping, the other gives the final numbers
dev_all = load_cases(CASES / "dev-v5")
final_cases = stratified_sample(dev_all, N_EVAL, seed=0)
used = {c.id for c in final_cases}
early_cases = stratified_sample([c for c in dev_all if c.id not in used], EARLY_N, seed=1)
print(len(final_cases), "final-eval cases;", len(early_cases), "early-stopping cases")
"""),
    md("## 10. The environment as TRL tools\nTRL turns the public methods `ask` and `dispose` into tools the model can call. `reward_func` returns the score each episode accumulated."),
    mod_cell("trl_env.py"),
    md("## 11. The rollout loop\nTRL runs tool calls one episode at a time, but each `ask` makes two network LLM calls. This patch runs all calls of one round in a thread pool (it asserts TRL's exact source, so a different TRL version fails loudly)."),
    mod_cell("rl_tools.py"),
    md("""
## 12. Train with GRPO
- **GRPO:** for each case the agent plays 8 episodes; each episode's reward is compared with the group's average, and the better-than-average behaviour is reinforced. No separate value model.
- **LoRA:** only small adapter matrices are trained (rank 16), so it fits in 15 GB.
- **Colocate:** vLLM generates the episodes inside this process on GPU 0 with the current weights. It stays loaded during the optimiser step (about 5 GB of GPU 0).
- **The agent thinks** (Qwen3 thinking mode ON) before each tool call, so episodes are thousands of tokens long.
- **T4:** no bf16, so fp16 base weights with fp32 LoRA adapters under fp16 autocast.
"""),
    code("""
import random
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoTokenizer, TrainerCallback
from trl import GRPOConfig

def balanced_rows(rows, dispositions, seed):
    # shuffle, then interleave the four triage levels so every step sees a similar mix
    rng, by = random.Random(seed), {}
    for r in rows:
        by.setdefault(dispositions[r["case_id"]], []).append(r)
    for v in by.values():
        rng.shuffle(v)
    out = []
    while any(by.values()):
        for k in sorted(by):
            if by[k]: out.append(by[k].pop())
    return out

train_cases = load_cases(CASES / "train-v5")
rows = build_rl_rows(train_cases, max_questions=11, prompt="zero_shot", seed=0)
rows = balanced_rows(rows, {c.id: c.disposition.value for c in train_cases}, seed=0)
os.environ["TENSORBOARD_LOGGING_DIR"] = f"{OUT}/tensorboard"
GENERATIONS, PROMPTS_PER_STEP = 8, 2         # 8 episodes per case, 2 cases per optimiser step

import shutil

class DevEarlyStopping(TrainerCallback):
    # Every EVAL_EVERY steps: save the adapter, load it into the GPU-1 policy server, play EARLY_N dev cases,
    # log dev/reward to the tracker, keep the best adapter, and stop when dev reward has not improved for PATIENCE
    # evals, or when the group reward spread (reward_std) has been ~0 for 3 steps (no learning signal left).
    def __init__(self, patience, min_delta=0.01, std_floor=0.02, std_steps=3):
        self.patience, self.min_delta, self.std_floor, self.std_steps = patience, min_delta, std_floor, std_steps
        self.best, self.bad, self.stds, self.trainer, self.stopped_for = -1e9, 0, [], None, None
    def on_log(self, args, state, control, logs=None, **kw):
        if logs and "reward" in logs:
            print(f"step {state.global_step}: " + " ".join(f"{k}={logs[k]:.3g}" for k in ("reward", "reward_std", "completions/mean_length", "completions/clipped_ratio", "loss", "grad_norm") if k in logs), flush=True)
        if logs and "reward_std" in logs:
            self.stds.append(logs["reward_std"])
            if len(self.stds) >= self.std_steps and max(self.stds[-self.std_steps:]) < self.std_floor:
                self.stopped_for = f"reward_std < {self.std_floor} for {self.std_steps} steps"
                control.should_training_stop = True
    def on_step_end(self, args, state, control, model=None, **kw):
        if state.global_step % EVAL_EVERY: return
        name, path = f"step{state.global_step}", f"{OUT}/grpo/adapter-step{state.global_step}"
        model.save_pretrained(path)
        load_adapter(name, path)
        s = summarise(evaluate(name, early_cases))
        unload_adapter(name)
        self.trainer.log({"dev/reward": s["reward"], "dev/reward_se": s["reward_se"], "dev/correct": s["correct"],
                          "dev/under": s["under"], "dev/red_flag_recall": s["red_flag_recall"]})
        print(f"[early-stop] step {state.global_step} dev {s}")
        if s["reward"] > self.best + self.min_delta:
            self.best, self.bad = s["reward"], 0
            shutil.rmtree(f"{OUT}/grpo/best", ignore_errors=True); shutil.copytree(path, f"{OUT}/grpo/best")
            self.best_step = state.global_step
        else:
            self.bad += 1
            if self.bad >= self.patience:
                self.stopped_for = f"dev reward did not improve for {self.patience} evals"
                control.should_training_stop = True
        shutil.rmtree(path, ignore_errors=True)

early = DevEarlyStopping(PATIENCE)

trainer = parallel_trainer_cls()(
    model=MODEL,
    processing_class=AutoTokenizer.from_pretrained(MODEL),
    reward_funcs=reward_func,                                      # the score each episode accumulated
    train_dataset=Dataset.from_list(rows),
    environment_factory=make_env_class(train_cases, complete),     # the `ask` / `dispose` tools
    peft_config=LoraConfig(r=16, lora_alpha=32, target_modules="all-linear", task_type="CAUSAL_LM"),
    args=GRPOConfig(
        output_dir=f"{OUT}/grpo",
        max_steps=STEPS,
        save_steps=max(1, STEPS // 4),
        per_device_train_batch_size=1,                             # one sequence per forward pass
        gradient_accumulation_steps=GENERATIONS * PROMPTS_PER_STEP,
        num_generations=GENERATIONS,
        max_completion_length=MAX_COMPLETION,
        learning_rate=1e-5,
        beta=0.0,                                                  # no KL penalty to the base model
        use_vllm=True,
        vllm_mode="colocate",                                      # vLLM inside this process, on GPU 0
        vllm_gpu_memory_utilization=0.35,
        vllm_max_model_length=MAX_COMPLETION + 2048,                # prompt + episode; the default (40960) needs more KV cache than fits
        mask_truncated_completions=True,                           # episodes cut off by the cap get no gradient
        chat_template_kwargs={"enable_thinking": True},            # the AGENT thinks before each tool call
        model_init_kwargs={"attn_implementation": "sdpa", "dtype": "float16"},
        fp16=True,
        gradient_checkpointing=True,
        log_completions=False,                                     # TRL prints a huge table per step otherwise; we print one line per step instead
        logging_steps=1,
        seed=0,
        report_to=REPORT_TO,                                       # TensorBoard files always, plus the live tracker if configured
    ),
)
early.trainer = trainer
trainer.add_callback(early)
trainer.train()
trainer.save_model(f"{OUT}/grpo/final")        # the LoRA adapter after the last step
print("training ended:", early.stopped_for or "reached STEPS")
history = [r for r in trainer.state.log_history if "reward" in r]
"""),
    md("## 13. Training reward per step"),
    code("""
for row in history:
    print({k: round(row[k], 3) for k in ("step", "reward", "reward_std", "completions/mean_length", "completions/clipped_ratio") if k in row})
"""),
    md("""
## 14. Evaluate base vs the best adapter on held-back dev cases
The policy server plays the same dev cases (disjoint from the early-stopping ones) with the base model and with the best adapter (the one with the highest dev reward during training, or the final adapter if no eval ran).
"""),
    code("""
best_dir = f"{OUT}/grpo/best" if os.path.isdir(f"{OUT}/grpo/best") else f"{OUT}/grpo/final"
print("evaluating adapter from", best_dir)
load_adapter("tuned", best_dir)
results = {}
for name, model_name in (("base", "base"), ("trained", "tuned")):
    rows_eval = evaluate(model_name, final_cases)
    results[name] = summarise(rows_eval)
    json.dump({"summary": results[name], "episodes": rows_eval}, open(f"{OUT}/eval-{name}.json", "w"), indent=1)
    print(name, results[name])
if TRACKER == "mlflow":
    mlflow.log_metrics({f"final/{n}_{k}": v for n, r in results.items() for k, v in r.items()})
    mlflow.set_tag("best_adapter", best_dir)
    mlflow.log_artifact(f"{OUT}/eval-base.json"); mlflow.log_artifact(f"{OUT}/eval-trained.json")
    mlflow.log_artifacts(best_dir, artifact_path="best_adapter")
    mlflow.end_run()
"""),
    md("## 15. Results and clean-up\nThe numbers above are the evidence: dev-set reward is the mean episode reward (higher is better; always saying `urgent` scores about 0.5 on the held-out set, and a perfect agent about 1.4). With few cases the standard error (`reward_se`) is large, so only a clear gap means anything."),
    code("""
sim_proc.terminate(); pol_proc.terminate()
print("base   :", results["base"])
print("trained:", results["trained"])
"""),
]

if __name__ == "__main__":  # the SFT notebook builder imports `cells` from here
    nb = {
        "cells": cells,
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    OUT.write_text(json.dumps(nb, indent=1))
    print(f"wrote {OUT} with {len(cells)} cells")
