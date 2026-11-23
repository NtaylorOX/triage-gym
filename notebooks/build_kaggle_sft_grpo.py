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
import gc, torch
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

base_model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float16, attn_implementation="sdpa").to("cuda")
base_model.config.use_cache = False
base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
base_model.enable_input_require_grads()
sft_model = get_peft_model(base_model, LoraConfig(r=16, lora_alpha=32, target_modules="all-linear", task_type="CAUSAL_LM"))
for p in sft_model.parameters():
    if p.requires_grad: p.data = p.data.float()       # fp32 adapters under fp16 autocast
sft_model.print_trainable_parameters()

class OneLine(TrainerCallback):
    def on_log(self, args, state, control, logs=None, **kw):
        if logs and "loss" in logs: print(f"sft step {state.global_step}: loss={logs['loss']:.4f} lr={logs.get('learning_rate', 0):.2e}", flush=True)
        if logs and "eval_loss" in logs: print(f"sft step {state.global_step}: VAL loss={logs['eval_loss']:.4f}", flush=True)

if TRACKER == "mlflow": mlflow.start_run(run_name="sft", nested=True)
sft_trainer = Trainer(
    model=sft_model,
    args=TrainingArguments(
        output_dir=SFT_DIR, num_train_epochs=SFT_EPOCHS, max_steps=4 if SMOKE else -1,
        per_device_train_batch_size=1, per_device_eval_batch_size=1, gradient_accumulation_steps=8,
        learning_rate=SFT_LR, lr_scheduler_type="cosine", warmup_ratio=0.05, fp16=True,
        logging_steps=1, eval_strategy="steps", eval_steps=SFT_EVAL_EVERY, save_strategy="steps", save_steps=SFT_EVAL_EVERY,
        save_total_limit=2, load_best_model_at_end=True, metric_for_best_model="eval_loss", greater_is_better=False,
        report_to=REPORT_TO, disable_tqdm=True, remove_unused_columns=False, seed=0),
    train_dataset=Dataset.from_list(enc_train), eval_dataset=Dataset.from_list(enc_val), data_collator=collate,
    callbacks=[OneLine(), EarlyStoppingCallback(early_stopping_patience=3)])
sft_trainer.train()
sft_model.save_pretrained(f"{SFT_DIR}/best")          # the best validation-loss step (reloaded by load_best_model_at_end)
if TRACKER == "mlflow": mlflow.end_run()
print("SFT done; best adapter saved to", f"{SFT_DIR}/best")
"""),
    md("### Dev check of the SFT adapter\nLoad the SFT adapter into the policy server (GPU 1) and play the early-stopping dev cases: does it still produce valid tool calls, and what does it score?"),
    code("""
load_adapter("sft", f"{SFT_DIR}/best")
sft_dev = summarise(evaluate("sft", early_cases))
print("SFT dev (early-stopping slice):", sft_dev)
if TRACKER == "mlflow": mlflow.log_metrics({f"sft_dev/{k}": v for k, v in sft_dev.items()})
# free GPU 0 for GRPO, then reopen the adapter as the trainable GRPO policy
del sft_trainer, sft_model, base_model
gc.collect(); torch.cuda.empty_cache()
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
