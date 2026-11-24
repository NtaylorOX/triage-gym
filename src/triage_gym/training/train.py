"""LoRA SFT with TRL that resumes from the Hugging Face Hub, so it can move between GPU providers.

    uv run --extra train python -m triage_gym.training.train configs/sft-smoke.yaml

Reads TRIAGE_RUN_ID and TRIAGE_HUB_REPO (set by the launchers in `triage_gym.gpu`) and HF_TOKEN. On start it
pulls the newest `runs/<run_id>/checkpoint-<step>/` from the Hub and resumes; after every save it pushes the
new checkpoint. Without the two variables it trains locally and never touches the Hub.

**Not run yet:** needs a GPU session and the `train` extra. The TRL/PEFT calls follow their documented
API from memory (unverified); expect small fixes on the first real run.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel

from triage_gym.gpu import checkpoint
from triage_gym.training.live import report_to


class TrainConfig(BaseModel):
    base_model: str
    data: str
    eval_data: str | None = None  # dev episodes (other conditions); eval loss is logged at every save
    output_dir: str = "out/sft"
    max_steps: int = 500
    save_steps: int = 100
    per_device_batch_size: int = 2
    grad_accum: int = 4
    learning_rate: float = 2e-4
    max_length: int = 2048
    lora_r: int = 16
    lora_alpha: int = 32
    lora_target: str = "all-linear"
    epochs: float | None = None  # when set, overrides max_steps
    logging_steps: int = 5
    seed: int = 0
    attn_implementation: str = "sdpa"  # PyTorch SDPA, which has a FlashAttention-2 backend built in
    liger: bool = (
        False  # Liger fused kernels (RMSNorm, RoPE, SwiGLU, fused cross-entropy); needs liger-kernel
    )
    check_kernels: bool = False  # fail at start if a required kernel is missing (see gpu/kernels.py)
    thinking: bool = False  # render and train the `reasoning_content` of assistant turns (<think> block)


def load_config(path: Path) -> TrainConfig:
    return TrainConfig.model_validate(yaml.safe_load(path.read_text()))


def step_of(folder: Path) -> int | None:
    m = re.fullmatch(r"checkpoint-(\d+)", folder.name)
    return int(m[1]) if m else None


def prepare_resume(
    hub: checkpoint.HubLike | None, repo: str | None, run_id: str | None, out: Path
) -> Path | None:
    """Return a local checkpoint folder to resume from, or None for a fresh run."""
    if hub is None or not repo or not run_id:
        return None
    return checkpoint.resume(hub, repo, run_id, out / "hub")


def per_turn_examples(
    rows: list[dict[str, Any]], tokenizer: Any, thinking: bool = False
) -> list[dict[str, str]]:
    """One prompt/completion pair per assistant turn, rendered with the model's own chat template.

    Rendering to strings here (rather than handing TRL message lists) keeps tool-call arguments as the
    template expects them, and lets the trainer put the loss on the completion only: the system prompt and
    the simulated patient's replies are not trained on. Qwen3 runs with thinking off, as at inference.
    """
    out = []
    for row in rows:
        msgs, tools = row["messages"], row.get("tools")
        for k, m in enumerate(msgs):
            if m["role"] != "assistant":
                continue
            kw = {"tools": tools, "tokenize": False, "enable_thinking": thinking}
            prompt = tokenizer.apply_chat_template(msgs[:k], add_generation_prompt=True, **kw)
            full = tokenizer.apply_chat_template(msgs[: k + 1], add_generation_prompt=False, **kw)
            if not full.startswith(prompt):
                raise ValueError(f"template is not prefix-stable at turn {k} of {row.get('case_id')}")
            out.append({"prompt": prompt, "completion": full[len(prompt) :]})
    return out


def make_push_callback(hub: checkpoint.HubLike, repo: str, run_id: str, log_dir: Path) -> Any:
    from transformers import TrainerCallback

    class PushToHub(TrainerCallback):  # type: ignore[misc]
        def on_save(self, args: Any, state: Any, control: Any, **kw: Any) -> None:
            folder = Path(args.output_dir) / f"checkpoint-{state.global_step}"
            checkpoint.push(hub, repo, run_id, state.global_step, folder)
            checkpoint.push_logs(hub, repo, run_id, log_dir)

        def on_train_end(self, args: Any, state: Any, control: Any, **kw: Any) -> None:
            checkpoint.push_logs(hub, repo, run_id, log_dir)

    return PushToHub()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("config", type=Path)
    cfg = load_config(ap.parse_args(argv).config)
    run_id, repo = os.environ.get("TRIAGE_RUN_ID"), os.environ.get("TRIAGE_HUB_REPO")

    from peft import LoraConfig
    from trl import SFTConfig, SFTTrainer

    from triage_gym.gpu.kernels import check_kernels

    if cfg.check_kernels:
        check_kernels(cfg.attn_implementation, cfg.liger)

    out = Path(cfg.output_dir)
    # Newer transformers dropped the `logging_dir` argument; TensorBoard reads this variable instead.
    os.environ.setdefault("TENSORBOARD_LOGGING_DIR", str(out / "logs"))
    hub = checkpoint.RealHub() if run_id and repo else None
    resume_from = prepare_resume(hub, repo, run_id, out)
    callbacks = [make_push_callback(hub, repo, run_id, out / "logs")] if hub and repo and run_id else []

    from datasets import Dataset
    from transformers import AutoTokenizer

    def load_rows(path: str) -> list[dict[str, Any]]:
        return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]

    rows = load_rows(cfg.data)
    tokenizer = AutoTokenizer.from_pretrained(cfg.base_model)
    examples = per_turn_examples(rows, tokenizer, cfg.thinking)
    eval_examples = (
        per_turn_examples(load_rows(cfg.eval_data), tokenizer, cfg.thinking) if cfg.eval_data else None
    )
    print(f"{len(rows)} episodes -> {len(examples)} assistant-turn examples")
    print("--- example completion ---\n" + examples[0]["completion"])

    trainer = SFTTrainer(
        model=cfg.base_model,
        # Text-only tokenizer: for multimodal checkpoints (Qwen3.5) TRL would otherwise load a full processor,
        # which needs torchvision and is not used for text training.
        processing_class=tokenizer,
        train_dataset=Dataset.from_list(examples),
        eval_dataset=Dataset.from_list(eval_examples) if eval_examples else None,
        args=SFTConfig(
            output_dir=str(out),
            max_steps=cfg.max_steps if cfg.epochs is None else -1,
            num_train_epochs=cfg.epochs if cfg.epochs is not None else 3.0,
            save_steps=cfg.save_steps,
            eval_strategy="steps" if eval_examples else "no",
            eval_steps=cfg.save_steps,
            per_device_eval_batch_size=cfg.per_device_batch_size,
            per_device_train_batch_size=cfg.per_device_batch_size,
            gradient_accumulation_steps=cfg.grad_accum,
            learning_rate=cfg.learning_rate,
            max_length=cfg.max_length,
            seed=cfg.seed,
            # MLflow only when a tracking server or store is configured (docs/tracing.md); never required.
            report_to=report_to(),
            logging_steps=cfg.logging_steps,
            bf16=True,
            use_liger_kernel=cfg.liger,
            model_init_kwargs={"attn_implementation": cfg.attn_implementation},
        ),
        peft_config=LoraConfig(
            r=cfg.lora_r, lora_alpha=cfg.lora_alpha, target_modules=cfg.lora_target, task_type="CAUSAL_LM"
        ),
        callbacks=callbacks,
    )
    trainer.train(resume_from_checkpoint=str(resume_from) if resume_from else None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
