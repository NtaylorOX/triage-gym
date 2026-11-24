"""Build notebooks/kaggle_sft_then_grpo_triage.ipynb: SFT warm-start, then GRPO, on Kaggle 2x T4.

    python notebooks/build_kaggle_sft_grpo.py

Starts from the single-process GRPO notebook (`build_kaggle_single_process.py`, on main) and adds one stage:
LoRA SFT on multi-turn episodes with the teacher's reasoning kept (MTMedDialog-derived plus synthetic), then
GRPO continues from that adapter. The dev evaluation compares base, SFT and SFT+GRPO on the same dev cases.
The existing notebook is not touched. Every edit below asserts that its anchor text exists, so a change in
the base builder fails here instead of silently producing a different notebook.
"""

from __future__ import annotations

import json
from pathlib import Path

import build_kaggle_single_process as base
from build_kaggle_single_process import code, md, mod_cell

OUT = Path(__file__).resolve().parent / "kaggle_sft_then_grpo_triage.ipynb"
cells = [dict(c) for c in base.cells]


def src(cell: dict) -> str:
    return "".join(cell["source"])


def find(needle: str, kind: str | None = None) -> int:
    hits = [i for i, c in enumerate(cells) if needle in src(c) and (kind is None or c["cell_type"] == kind)]
    assert len(hits) == 1, f"anchor {needle!r} matched {len(hits)} cells"
    return hits[0]


def edit(needle: str, old: str, new: str, kind: str | None = None) -> None:
    i = find(needle, kind)
    text = src(cells[i])
    assert text.count(old) == 1, f"{old!r} occurs {text.count(old)} times in the cell with {needle!r}"
    cells[i] = {**cells[i], "source": text.replace(old, new).splitlines(True)}


# --- title and settings ----------------------------------------------------------------------------------
cells[0] = md("""
# Triage agent: SFT warm-start, then GRPO, on Kaggle (2x T4)

**What this does.** A small language model (Qwen3-1.7B) plays a triage nurse that talks to a *simulated patient*:
it asks questions, then decides `emergency`, `urgent`, `routine` or `self_care`.
1. **SFT warm-start (new).** LoRA supervised fine-tuning on multi-turn episodes where the agent **reasons, asks, reasons, decides**.
   The data is (a) dialogues derived from MTMedDialog (the DoctorAgent-RL dataset) and (b) synthetic episodes. This is the
   "SFT, then RL" recipe of DoctorAgent-RL. The levels, red flags and reasoning of (a) are LLM-written reference labels
   (unvalidated), and the reasoning was written knowing the answer. **Private data: do not publish this notebook with its dataset.**
2. **GRPO.** Reinforcement learning against the simulated patient, continuing from the SFT adapter (set
   `CONTINUE_FROM_SFT = False` to start GRPO from the base model instead).
3. **Evaluation** of base vs SFT vs SFT+GRPO on **dev cases whose conditions are not in training**.

**Before you run** (Session options): *Accelerator* = **GPU T4 x2**, *Internet* = **On**, and the dataset
**triage-gym-cases** attached under *Input* with the case folders and the three `sft-*.jsonl` files in it. `SMOKE = True` runs a few steps to check
everything works; set it to `False` for the real run.

**GPU use.** GPU 0: SFT, then the GRPO trainer and its vLLM rollouts. GPU 1: a frozen patient simulator and a policy server for dev evaluations.

**Honest caveats.** A 1.7B simulator is noisy, the dev set is small, so only a clear gap between the three scores means
anything. Research artefact, **not medical advice**. **Not run end to end as built**: see the pull request for what was checked.
""")

edit("N_EVAL = 8 if SMOKE", 'PATIENCE = 3                       # stop after this many dev evals without improvement\n',
     'PATIENCE = 3                       # stop after this many dev evals without improvement\n'
     'SFT_EPOCHS = 2                     # passes over the SFT episodes (early stopping on validation loss picks the best step)\n'
     'SFT_LR = 1e-4                      # LoRA learning rate\n'
     'SFT_MAX_LEN = 4096                 # episodes longer than this many tokens are dropped\n'
     'SFT_EVAL_EVERY = 2 if SMOKE else 40   # optimiser steps between validation-loss checks\n'
     'CONTINUE_FROM_SFT = True           # GRPO starts from the SFT adapter (False: fresh LoRA on the base model)\n')
edit("RUN_NAME = ", "'smoke' if SMOKE else 'trial'", "'smoke' if SMOKE else 'run'")
edit("RUN_NAME = ", 'f"triage-grpo-{', 'f"triage-sft-grpo-{')
edit("RUN_NAME = ", '"patience": PATIENCE})', '"patience": PATIENCE,\n                       "sft_epochs": SFT_EPOCHS, "sft_lr": SFT_LR, "continue_from_sft": CONTINUE_FROM_SFT})')

# --- SFT data (after the case data cell) -----------------------------------------------------------------
i = find("assert n_train and n_dev", "code") + 1
cells[i:i] = [
    md("""
## 2b. SFT data
The three files below (in the same dataset, as loose files or as `sft-data.zip`) are: `sft-mtmed.train.jsonl` / `sft-mtmed.val.jsonl` (MTMedDialog-derived episodes)
and `sft-think-v5.jsonl` (synthetic episodes from the 82 training conditions, with a teacher's reasoning). Each episode is a chat:
system prompt, the patient's opening, then assistant turns that **think** and call `ask` or `dispose`, with the patient's reply as a tool message.
Nothing from the dev conditions or the sealed held-out sets is in here.
"""),
    code("""
import hashlib, json, random
SFT_DATA = Path("/kaggle/working/sft")
for z in glob.glob("/kaggle/input/**/sft-data.zip", recursive=True):       # a zip, if Kaggle left it packed
    zipfile.ZipFile(z).extractall(SFT_DATA)
SFT_DATA.mkdir(exist_ok=True)
for f in glob.glob("/kaggle/input/**/sft-*.jsonl", recursive=True):         # or loose files (Kaggle unpacks zips on upload)
    shutil.copy(f, SFT_DATA)
need = ["sft-mtmed.train.jsonl", "sft-mtmed.val.jsonl", "sft-think-v5.jsonl"]
missing = [f for f in need if not (SFT_DATA / f).exists()]
assert not missing, f"missing {missing}; put the three sft jsonl files (or sft-data.zip) in the attached dataset. /kaggle/input: {os.listdir('/kaggle/input')}"
def read_jsonl(p): return [json.loads(l) for l in open(p)]
synthetic = read_jsonl(SFT_DATA / "sft-think-v5.jsonl")
in_val = lambda cid: int(hashlib.sha1(cid.encode()).hexdigest(), 16) % 100 < 5   # 5% of synthetic cases go to validation, by case
sft_train = read_jsonl(SFT_DATA / "sft-mtmed.train.jsonl") + [r for r in synthetic if not in_val(r["case_id"])]
sft_val = read_jsonl(SFT_DATA / "sft-mtmed.val.jsonl") + [r for r in synthetic if in_val(r["case_id"])]
random.Random(0).shuffle(sft_train)
if SMOKE: sft_train, sft_val = sft_train[:48], sft_val[:12]
def level_of(r):
    d = [m for m in r["messages"] if m["role"] == "assistant" and m.get("tool_calls") and m["tool_calls"][0]["function"]["name"] == "dispose"]
    return d[-1]["tool_calls"][0]["function"]["arguments"]["level"] if d else "none"
from collections import Counter
print(len(sft_train), "train episodes", dict(Counter(map(level_of, sft_train))))
print(len(sft_val), "validation episodes")
"""),
]

# --- SFT stage (before GRPO) -----------------------------------------------------------------------------
i = find("## 12. Train with GRPO", "markdown")
cells[i:i] = [
    md("""
## 11b. SFT warm-start (LoRA)
Plain supervised fine-tuning: the model reads an episode and is trained to produce **only the assistant turns** (its reasoning and its tool calls);
the system prompt, the patient's words and the tool replies are context with no loss. Rank-16 LoRA on fp16 weights (T4 has no bf16), trainable
weights in fp32, gradient checkpointing. Validation loss is checked every few steps; the best step is kept and training stops after 3 checks without improvement.
"""),
    mod_cell("sft_mask.py"),
    code("""
import gc, math, torch
from datasets import Dataset
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, EarlyStoppingCallback, Trainer, TrainerCallback, TrainingArguments

SFT_DIR = f"{OUT}/sft"
tok = AutoTokenizer.from_pretrained(MODEL)
SYSTEM = tool_prompt(11, "zero_shot")      # the same instructions the GRPO episodes and the dev evaluation use

def encode(rows):
    out, dropped = [], 0
    for r in rows:
        msgs = [{**m, "content": SYSTEM} if m["role"] == "system" else m for m in r["messages"]]
        e = tokenize_episode(tok, msgs, r["tools"], SFT_MAX_LEN)
        if e is None: dropped += 1
        else: out.append(e)
    return out, dropped

enc_train, d1 = encode(sft_train)
enc_val, d2 = encode(sft_val)
n_tok = sum(len(e["input_ids"]) for e in enc_train); n_lab = sum(sum(l != -100 for l in e["labels"]) for e in enc_train)
print(f"{len(enc_train)} train / {len(enc_val)} val episodes ({d1 + d2} dropped as longer than {SFT_MAX_LEN} tokens); "
      f"{n_lab / n_tok:.0%} of tokens carry loss")
assert enc_train and enc_val and n_lab > 0

def collate(batch):
    n = max(len(b["input_ids"]) for b in batch)
    pad = tok.pad_token_id
    return {"input_ids": torch.tensor([b["input_ids"] + [pad] * (n - len(b["input_ids"])) for b in batch]),
            "attention_mask": torch.tensor([[1] * len(b["input_ids"]) + [0] * (n - len(b["input_ids"])) for b in batch]),
            "labels": torch.tensor([b["labels"] + [-100] * (n - len(b["labels"])) for b in batch])}

class OneLine(TrainerCallback):
    def on_log(self, args, state, control, logs=None, **kw):
        if logs and "loss" in logs: print(f"sft step {state.global_step}: loss={logs['loss']:.4f} lr={logs.get('learning_rate', 0):.2e}", flush=True)
        if logs and "eval_loss" in logs: print(f"sft step {state.global_step}: VAL loss={logs['eval_loss']:.4f}", flush=True)

class SftBackup(TrainerCallback):
    def on_save(self, args, state, control, **kw): backup(f"sft checkpoint {state.global_step}")

def run_sft():
    # Everything lives inside this function, so its GPU memory is released when it returns.
    base_model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float16, attn_implementation="sdpa").to("cuda")
    base_model.config.use_cache = False
    base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base_model.enable_input_require_grads()
    model = get_peft_model(base_model, LoraConfig(r=16, lora_alpha=32, target_modules="all-linear", task_type="CAUSAL_LM"))
    for p in model.parameters():
        if p.requires_grad: p.data = p.data.float()       # fp32 adapters under fp16 autocast
    model.print_trainable_parameters()
    SFT_WARMUP = max(1, int(0.05 * math.ceil(len(enc_train) / 8) * SFT_EPOCHS))   # 5% of the optimiser steps
    if TRACKER == "mlflow": mlflow.start_run(run_name="sft", nested=True)
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=SFT_DIR, num_train_epochs=SFT_EPOCHS, max_steps=4 if SMOKE else -1,
            per_device_train_batch_size=1, per_device_eval_batch_size=1, gradient_accumulation_steps=8,
            learning_rate=SFT_LR, lr_scheduler_type="cosine", warmup_steps=SFT_WARMUP, fp16=True,   # (`warmup_ratio` is gone in transformers 5)
            logging_steps=1, eval_strategy="steps", eval_steps=SFT_EVAL_EVERY, save_strategy="steps", save_steps=SFT_EVAL_EVERY,
            save_total_limit=2, load_best_model_at_end=True, metric_for_best_model="eval_loss", greater_is_better=False,
            report_to=REPORT_TO, disable_tqdm=True, remove_unused_columns=False, seed=0),
        train_dataset=Dataset.from_list(enc_train), eval_dataset=Dataset.from_list(enc_val), data_collator=collate,
        callbacks=[OneLine(), SftBackup(), TimeBudget(), EarlyStoppingCallback(early_stopping_patience=3)])
    trainer.train(resume_from_checkpoint=last_checkpoint(SFT_DIR))
    model.save_pretrained(f"{SFT_DIR}/best")          # the best validation-loss step (reloaded by load_best_model_at_end)
    open(f"{SFT_DIR}/best/DONE", "w").write("ok")
    if TRACKER == "mlflow": mlflow.end_run()
    print("SFT done; best adapter saved to", f"{SFT_DIR}/best")

if os.path.exists(f"{SFT_DIR}/best/DONE"):
    print("SFT already finished in the resumed run; skipping it")
else:
    run_sft()
gc.collect(); torch.cuda.empty_cache()
backup("sft done")
"""),
    md("### Dev check of the SFT adapter\nLoad the SFT adapter into the policy server (GPU 1) and play the early-stopping dev cases: does it still produce valid tool calls, and what does it score?"),
    code("""
load_adapter("sft", f"{SFT_DIR}/best")
sft_dev = summarise(evaluate("sft", early_cases))
print("SFT dev (early-stopping slice):", sft_dev)
if TRACKER == "mlflow": mlflow.log_metrics({f"sft_dev/{k}": v for k, v in sft_dev.items()})
# reopen the adapter as the trainable GRPO policy
if CONTINUE_FROM_SFT:
    policy_model = PeftModel.from_pretrained(
        AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float16, attn_implementation="sdpa"),
        f"{SFT_DIR}/best", is_trainable=True)
else:
    policy_model = MODEL
print("GRPO policy:", "SFT adapter, trainable" if CONTINUE_FROM_SFT else "base model + fresh LoRA")
"""),
]

# --- GRPO continues from the SFT adapter ------------------------------------------------------------------
edit("trainer = parallel_trainer_cls()(", "    model=MODEL,\n", "    model=policy_model,\n")
edit("trainer = parallel_trainer_cls()(", '    peft_config=LoraConfig(r=16, lora_alpha=32, target_modules="all-linear", task_type="CAUSAL_LM"),\n',
     '    peft_config=None if CONTINUE_FROM_SFT else LoraConfig(r=16, lora_alpha=32, target_modules="all-linear", task_type="CAUSAL_LM"),\n')
edit("trainer = parallel_trainer_cls()(", '        model_init_kwargs={"attn_implementation": "sdpa", "dtype": "float16"},\n',
     '        model_init_kwargs=None if CONTINUE_FROM_SFT else {"attn_implementation": "sdpa", "dtype": "float16"},   # a loaded model needs none\n')

# --- memory fixes learned on the first full GRPO run (PR 24): OOM in the backward pass on GPU 0 ----------------
edit("N_EVAL = 8 if SMOKE", 'os.environ["CUDA_VISIBLE_DEVICES"] = "0"',
     'os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"   # less fragmentation; set before torch loads CUDA\n'
     'os.environ["CUDA_VISIBLE_DEVICES"] = "0"')
edit("trainer = parallel_trainer_cls()(", "        vllm_gpu_memory_utilization=0.35,\n",
     "        vllm_gpu_memory_utilization=0.35,\n"
     "        vllm_enable_sleep_mode=True,                               # frees vLLM's memory on GPU 0 during the optimiser step\n")
# a bigger early-stopping slice of the dev set (final eval keeps N_EVAL cases; 120 of the 160 dev cases in total)
edit("N_EVAL = 8 if SMOKE", "EARLY_N = 4 if SMOKE else 24", "EARLY_N = 4 if SMOKE else 40")

# --- long-run support: per-run folder, Hugging Face backup, resume, wall-clock budget ------------------------
HF_REPO = "NTaylor/triage-gym-checkpoints"
edit("N_EVAL = 8 if SMOKE", "import os, subprocess, socket\n", "import os, subprocess, socket, time\n")
edit("N_EVAL = 8 if SMOKE", "STEPS = 2 if SMOKE else 20 ", "STEPS = 2 if SMOKE else 60 ")
edit("N_EVAL = 8 if SMOKE", "EVAL_EVERY = 1 if SMOKE else 4 ", "EVAL_EVERY = 1 if SMOKE else 5 ")
edit("N_EVAL = 8 if SMOKE", 'OUT = "/kaggle/working/out"\nos.makedirs(OUT, exist_ok=True)\n',
     'RESUME_RUN = ""                    # to continue an earlier run after a stop or crash: its RUN_ID (a timestamp), e.g. "20261124-081500"\n'
     'TIME_BUDGET_H = 10.5               # stop training gracefully after this many hours; Kaggle kills the session at 12 h and the final eval needs ~1 h\n'
     'SAVE_EVERY = 1 if SMOKE else 5     # GRPO checkpoint every this many steps\n'
     'START_TIME = time.time()\n'
     'RUN_ID = RESUME_RUN or time.strftime("%Y%m%d-%H%M%S")      # one folder per run, so a new run never overwrites an old one\n'
     'OUT = f"/kaggle/working/runs/{RUN_ID}"\nos.makedirs(OUT, exist_ok=bool(RESUME_RUN))\nprint("this run writes to", OUT)\n')
edit("N_EVAL = 8 if SMOKE", 'print("2 GPUs and internet OK")\n',
     'print("2 GPUs and internet OK")\n'
     'BACKUP = True\n'
     'try:\n    from kaggle_secrets import UserSecretsClient\n    os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")\n'
     'except Exception:\n    os.environ.setdefault("HF_TOKEN", "")\n'
     'if not os.environ["HF_TOKEN"]:\n'
     '    if not SMOKE: raise SystemExit("No HF_TOKEN secret. Add-ons > Secrets > add HF_TOKEN (write access) and tick Attached, then run again.")\n'
     '    BACKUP = False; print("WARNING: no HF_TOKEN secret, so this SMOKE run does not back up to Hugging Face")\n')
edit("!pip freeze > /kaggle/working/out/versions.txt", "!pip freeze > /kaggle/working/out/versions.txt\n!grep -i -E \"^(vllm|trl|transformers|peft|torch|accelerate)==\" /kaggle/working/out/versions.txt",
     '!pip freeze > {OUT}/versions.txt\n!grep -i -E "^(vllm|trl|transformers|peft|torch|accelerate)==" {OUT}/versions.txt')
edit("RUN_NAME = ", "RUN_NAME = f\"triage-sft-grpo-{'smoke' if SMOKE else 'run'}\"", "RUN_NAME = f\"triage-sft-grpo-{'smoke' if SMOKE else 'run'}-{RUN_ID}\"")

BACKUP_CODE = f"""
import glob, json, shutil, sqlite3
from transformers import TrainerCallback
HF_REPO = "{HF_REPO}"
HF_PREFIX = f"kaggle-runs/{{RUN_ID}}"
if BACKUP:
    from huggingface_hub import HfApi, snapshot_download
    hf = HfApi(token=os.environ["HF_TOKEN"])
    hf.create_repo(HF_REPO, repo_type="model", private=True, exist_ok=True)   # fails here, not after an hour, if the token cannot write
BACKUP_IGNORE = ["mlflow.db", "mlflow.db-*", "mlflow-snapshot.db"]

def backup(tag, strict=False):
    # Push the run folder to the private HF repo (checkpoints included, so a run can be resumed). Never raises unless strict.
    if not BACKUP: return False
    try:
        json.dump({{"run_id": RUN_ID, "last_backup": tag, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "smoke": SMOKE, "steps": STEPS}},
                  open(f"{{OUT}}/RUN_INFO.json", "w"))
        if os.path.exists(f"{{OUT}}/mlflow.db"):      # copy the live database safely; a plain file copy can catch it mid-write
            src, dst = sqlite3.connect(f"{{OUT}}/mlflow.db"), sqlite3.connect(f"{{OUT}}/mlflow-snapshot.db")
            src.backup(dst); src.close(); dst.close()
            hf.upload_file(path_or_fileobj=f"{{OUT}}/mlflow-snapshot.db", path_in_repo=f"{{HF_PREFIX}}/mlflow.db", repo_id=HF_REPO, repo_type="model")
        hf.upload_folder(folder_path=OUT, path_in_repo=HF_PREFIX, repo_id=HF_REPO, repo_type="model",
                         ignore_patterns=BACKUP_IGNORE, commit_message=f"{{RUN_ID}}: {{tag}}")
        print(f"[backup] {{tag}} -> hf.co/{{HF_REPO}}/tree/main/{{HF_PREFIX}}", flush=True)
        return True
    except Exception as e:
        if strict: raise
        print(f"[backup] WARNING: {{tag}} failed ({{type(e).__name__}}: {{e}}); will retry at the next backup", flush=True)
        return False

def last_checkpoint(folder):
    # newest `checkpoint-<step>` folder inside `folder`, or None
    cks = [d for d in glob.glob(f"{{folder}}/checkpoint-*") if os.path.isdir(d) and d.rsplit("-", 1)[-1].isdigit()]
    return max(cks, key=lambda d: int(d.rsplit("-", 1)[-1])) if cks else None

class TimeBudget(TrainerCallback):
    # Stop gracefully when the wall-clock budget is used, so the final evaluation still fits in Kaggle's 12 hours.
    def on_step_end(self, args, state, control, **kw):
        if time.time() - START_TIME > TIME_BUDGET_H * 3600:
            print(f"[budget] {{TIME_BUDGET_H}} h used at step {{state.global_step}}: stopping training here", flush=True)
            control.should_training_stop = True

if RESUME_RUN:
    assert BACKUP, "resuming needs the HF_TOKEN secret"
    snapshot_download(HF_REPO, repo_type="model", allow_patterns=[f"{{HF_PREFIX}}/*"], local_dir="/kaggle/working/hf-resume", token=os.environ["HF_TOKEN"])
    shutil.copytree(f"/kaggle/working/hf-resume/{{HF_PREFIX}}", OUT, dirs_exist_ok=True)
    print("resumed from", HF_PREFIX, "| SFT checkpoint:", last_checkpoint(f"{{OUT}}/sft"), "| GRPO checkpoint:", last_checkpoint(f"{{OUT}}/grpo"))
backup("start", strict=True)
"""
i = find("## 1b. Tracking with MLflow", "markdown")
cells[i:i] = [
    md("""
## 1a. Run folder, Hugging Face backup, resume and time budget
Each run writes to its own folder `runs/<RUN_ID>`. `backup(tag)` pushes that folder (adapters, checkpoints with optimiser state, metrics, eval files, logs, an MLflow snapshot) to the private repo `NTaylor/triage-gym-checkpoints` under `kaggle-runs/<RUN_ID>/`:
at the start, after SFT, at every SFT and GRPO checkpoint, after every dev eval, if training crashes or is stopped, and at the end. A failed upload only warns; the next backup retries.
**To resume** after a crash or a session timeout: set `RESUME_RUN = "<RUN_ID>"` in the first cell (the id is printed at the top of the earlier run and is the folder name in the repo), then run all. The notebook downloads that folder, skips a finished SFT, continues an unfinished SFT or GRPO from its newest checkpoint.
(Early-stopping counters restart on resume; the best adapter so far is kept.) Training also stops by itself after `TIME_BUDGET_H` hours so the final evaluation fits in Kaggle's 12.
Needs a Kaggle secret `HF_TOKEN` with write access, attached to this notebook (required unless `SMOKE`).
"""),
    code(BACKUP_CODE),
]

# GRPO: checkpoints, backup, time budget, resume, crash-safe
edit("trainer = parallel_trainer_cls()(", "        save_steps=max(1, STEPS // 4),\n", "        save_steps=SAVE_EVERY,\n        save_total_limit=2,\n")
edit("trainer = parallel_trainer_cls()(", "early = DevEarlyStopping(PATIENCE)\n",
     "class GrpoBackup(TrainerCallback):\n"
     "    # added after DevEarlyStopping, so each dev eval and best-adapter copy is already on disk when this runs\n"
     "    def on_step_end(self, args, state, control, **kw):\n"
     '        if state.global_step % EVAL_EVERY == 0: backup(f"grpo step {state.global_step}")\n'
     "    def on_save(self, args, state, control, **kw):\n"
     '        backup(f"grpo checkpoint {state.global_step}")\n\n'
     "early = DevEarlyStopping(PATIENCE)\n")
edit("trainer = parallel_trainer_cls()(", "trainer.add_callback(early)\n", "trainer.add_callback(early)\ntrainer.add_callback(GrpoBackup())\ntrainer.add_callback(TimeBudget())\n")
edit("trainer = parallel_trainer_cls()(", 'trainer.train()\ntrainer.save_model(f"{OUT}/grpo/final")        # the LoRA adapter after the last step\n',
     'try:\n'
     '    trainer.train(resume_from_checkpoint=last_checkpoint(f"{OUT}/grpo"))\n'
     '    trainer.save_model(f"{OUT}/grpo/final")        # the LoRA adapter after the last step\n'
     'except BaseException as e:                         # includes KeyboardInterrupt (the Stop button)\n'
     '    print(f"[training] stopped early: {type(e).__name__}: {e}", flush=True)\n'
     '    try: trainer.save_model(f"{OUT}/grpo/interrupted")\n'
     '    except Exception as e2: print("[training] could not save the adapter:", e2)\n'
     '    if TRACKER == "mlflow":\n'
     '        try: mlflow.end_run("FAILED")\n'
     '        except Exception: pass\n'
     '    raise\n'
     'finally:\n'
     '    backup("grpo training end (finished, crashed or interrupted)")\n')
edit("best_dir = ", "    mlflow.end_run()", '    mlflow.end_run()\nbackup("final eval")')
edit("sim_proc.terminate(); pol_proc.terminate()", "sim_proc.terminate(); pol_proc.terminate()\n",
     'sim_proc.terminate(); pol_proc.terminate()\nbackup("complete", strict=BACKUP)\n'
     'if BACKUP: print("Everything is saved at https://huggingface.co/" + HF_REPO + "/tree/main/" + HF_PREFIX)\n')

# --- three-way evaluation ---------------------------------------------------------------------------------
edit("best_dir = ", '(("base", "base"), ("trained", "tuned"))', '(("base", "base"), ("sft", "sft"), ("sft_grpo", "tuned"))')
edit("best_dir = ", 'mlflow.log_artifact(f"{OUT}/eval-base.json"); mlflow.log_artifact(f"{OUT}/eval-trained.json")',
     'for n in results: mlflow.log_artifact(f"{OUT}/eval-{n}.json")')
edit("## 14. Evaluate base vs the best adapter", "## 14. Evaluate base vs the best adapter on held-back dev cases",
     "## 14. Evaluate base vs SFT vs SFT+GRPO on held-back dev cases", "markdown")
edit('print("base   :", results["base"])', 'print("trained:", results["trained"])',
     'print("sft    :", results["sft"])\nprint("sft+grpo:", results["sft_grpo"])')

nb = {
    "cells": cells,
    "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
    "nbformat": 4,
    "nbformat_minor": 5,
}
if __name__ == "__main__":
    OUT.write_text(json.dumps(nb, indent=1))
    print(f"wrote {OUT} with {len(cells)} cells")
