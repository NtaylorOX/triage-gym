"""Stage 1: LoRA supervised warm-start on multi-turn tool-call episodes (loss on the assistant turns only).

The model reads an episode and is trained to produce its reasoning and tool calls; the system prompt, the
patient's
words and the tool replies are context with no loss. Rank-16 LoRA, trainable weights in fp32 under
autocast, gradient
checkpointing. Validation loss is checked every few steps, the best step is kept, and training stops after
3 checks
without improvement. A finished SFT leaves `sft/best/DONE`; a rerun (or a resume) skips it, or continues
from the
newest checkpoint.
"""

from __future__ import annotations

import json
import math
from typing import Any

from triage_gym.core.prompts import tool_prompt
from triage_gym.data.sft_mask import tokenize_episode
from triage_gym.training.runkit import data, servers, tracking
from triage_gym.training.runkit.run import Run, last_checkpoint, time_budget_callback


def encode_all(
    tok: Any, rows: list[dict[str, Any]], max_len: int, system: str
) -> tuple[list[dict[str, list[int]]], int]:
    out: list[dict[str, list[int]]] = []
    dropped = 0
    for r in rows:
        msgs = [{**m, "content": system} if m["role"] == "system" else m for m in r["messages"]]
        e = tokenize_episode(tok, msgs, r["tools"], max_len)
        if e is None:
            dropped += 1
        else:
            out.append(e)
    return out, dropped


def collate_fn(pad_id: int) -> Any:
    import torch

    def collate(batch: list[dict[str, list[int]]]) -> dict[str, Any]:
        n = max(len(b["input_ids"]) for b in batch)
        return {
            "input_ids": torch.tensor([b["input_ids"] + [pad_id] * (n - len(b["input_ids"])) for b in batch]),
            "attention_mask": torch.tensor(
                [[1] * len(b["input_ids"]) + [0] * (n - len(b["input_ids"])) for b in batch]
            ),
            "labels": torch.tensor([b["labels"] + [-100] * (n - len(b["labels"])) for b in batch]),
        }

    return collate


def run_sft(run: Run, report_to: list[str]) -> None:
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        EarlyStoppingCallback,
        Trainer,
        TrainerCallback,
        TrainingArguments,
    )

    cfg = run.cfg
    sft_dir = run.out / "sft"
    files = data.find_sft_files(cfg, run.out / "sft-data")
    train, val = data.sft_splits(cfg, files, run.smoke)
    print(
        len(train), "train episodes", data.describe(train), "|", len(val), "validation episodes", flush=True
    )
    tok = AutoTokenizer.from_pretrained(cfg.model)
    system = tool_prompt(cfg.max_questions, "zero_shot")  # the instructions GRPO and the dev evaluation use
    enc_train, d1 = encode_all(tok, train, cfg.sft_max_len, system)
    enc_val, d2 = encode_all(tok, val, cfg.sft_max_len, system)
    n_tok = sum(len(e["input_ids"]) for e in enc_train)
    n_lab = sum(sum(x != -100 for x in e["labels"]) for e in enc_train)
    print(
        f"{len(enc_train)} train / {len(enc_val)} val episodes ({d1 + d2} dropped, over "
        f"{cfg.sft_max_len} tokens); {n_lab / n_tok:.0%} of tokens carry loss",
        flush=True,
    )
    assert enc_train and enc_val and n_lab > 0

    class OneLine(TrainerCallback):  # type: ignore[misc]
        def on_log(self, args: Any, state: Any, control: Any, logs: Any = None, **kw: Any) -> None:
            if logs and "loss" in logs:
                lr = logs.get("learning_rate", 0)
                print(f"sft step {state.global_step}: loss={logs['loss']:.4f} lr={lr:.0e}", flush=True)
            if logs and "eval_loss" in logs:
                print(f"sft step {state.global_step}: VAL loss={logs['eval_loss']:.4f}", flush=True)

    class SftBackup(TrainerCallback):  # type: ignore[misc]
        def on_save(self, args: Any, state: Any, control: Any, **kw: Any) -> None:
            run.backup(f"sft checkpoint {state.global_step}")

    dtype = getattr(torch, cfg.dtype)
    base = AutoModelForCausalLM.from_pretrained(cfg.model, dtype=dtype, attn_implementation="sdpa").to("cuda")
    base.config.use_cache = False
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base.enable_input_require_grads()
    model = get_peft_model(
        base,
        LoraConfig(
            r=cfg.lora_r, lora_alpha=2 * cfg.lora_r, target_modules="all-linear", task_type="CAUSAL_LM"
        ),
    )
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()  # fp32 adapters under autocast
    model.print_trainable_parameters()
    warmup = max(
        1, int(0.05 * math.ceil(len(enc_train) / cfg.sft_batch_accum) * cfg.sft_epochs)
    )  # 5% of steps
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(sft_dir),
            num_train_epochs=cfg.sft_epochs,
            max_steps=cfg.sft_max_steps,
            per_device_train_batch_size=1,
            per_device_eval_batch_size=1,
            gradient_accumulation_steps=cfg.sft_batch_accum,
            learning_rate=cfg.sft_lr,
            lr_scheduler_type="cosine",
            warmup_steps=warmup,
            fp16=cfg.precision == "fp16",
            bf16=cfg.precision == "bf16",
            logging_steps=1,
            eval_strategy="steps",
            eval_steps=cfg.sft_eval_every,
            save_strategy="steps",
            save_steps=cfg.sft_eval_every,
            save_total_limit=2,
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            greater_is_better=False,
            report_to=report_to,
            disable_tqdm=True,
            remove_unused_columns=False,
            seed=cfg.seed,
        ),
        train_dataset=Dataset.from_list(enc_train),
        eval_dataset=Dataset.from_list(enc_val),
        data_collator=collate_fn(tok.pad_token_id),
        callbacks=[
            OneLine(),
            SftBackup(),
            time_budget_callback(run),
            EarlyStoppingCallback(early_stopping_patience=3),
        ],
    )
    trainer.train(resume_from_checkpoint=last_checkpoint(sft_dir))
    model.save_pretrained(
        sft_dir / "best"
    )  # the best validation-loss step (load_best_model_at_end reloaded it)
    (sft_dir / "best" / "DONE").write_text("ok")
    print("SFT done; best adapter saved to", sft_dir / "best", flush=True)


def main(run: Run) -> None:
    done = run.out / "sft" / "best" / "DONE"
    if done.exists():
        print("SFT already finished in this run; skipping it", flush=True)
        return
    report_to = ["tensorboard"]
    if tracking.start(run, {"model": run.cfg.model, "stage": "sft"}):
        import mlflow

        mlflow.start_run(run_name="sft", nested=True)
        report_to.append("mlflow")
    try:
        run_sft(run, report_to)
    except BaseException:
        tracking.end("FAILED")
        raise
    finally:
        run.backup("sft end")
    tracking.end()  # nested sft run
    tracking.end()  # parent
    dev_check(run)


def dev_check(run: Run) -> None:
    """Play the early-stopping dev cases with the SFT adapter: valid tool calls? what score?"""
    cfg = run.cfg
    if cfg.eval_every <= 0:
        return
    from openai import OpenAI

    from triage_gym.training.runkit.policy_eval import evaluate, save_transcripts, split_dev, summarise

    servers.start(cfg, servers.sim_roles(cfg, ["sim", "policy"]), servers.folder(cfg))
    complete = servers.make_complete(cfg)
    early, _ = split_dev(data.load_split(cfg, "dev"), cfg.early_n, cfg.final_n)
    servers.load_adapter(cfg, "sft", str(run.out / "sft" / "best"))
    policy = OpenAI(base_url=cfg.policy_url, api_key="x", timeout=600, max_retries=2)
    rows = evaluate(
        policy,
        "sft",
        early,
        complete,
        thinking=cfg.agent_thinking,
        max_tokens=cfg.turn_max_tokens,
        max_failed=cfg.max_failed_episodes,
    )
    s = summarise(rows)
    save_transcripts(run.out / "transcripts" / "sft-dev.jsonl", rows, "sft", limit=3)
    print("SFT dev (early-stopping slice):", s, flush=True)
    (run.out / "sft-dev.json").write_text(json.dumps(s))
    servers.unload_adapter(cfg, "sft")
    run.backup("sft dev check")
