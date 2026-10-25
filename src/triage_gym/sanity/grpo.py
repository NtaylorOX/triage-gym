"""GRPO on the GSM8K tool environment with TRL's `environment_factory`, resuming from the Hub like `train.py`.

    uv run --extra train python -m triage_gym.sanity.grpo configs/sanity-grpo-qwen35-2b.yaml

Reads TRIAGE_RUN_ID, TRIAGE_HUB_REPO and HF_TOKEN as `train.py` does and reuses its Hub push callback.
`init_adapter` (a checkpoint-repo run id, e.g. the SFT run) is merged into the base weights first, so GRPO
trains a fresh LoRA on top of the SFT model. **Not run yet:** the GRPOConfig names below follow the TRL docs
read in docs/trl-spike.md; expect fixes on the first GPU run.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import yaml
from pydantic import BaseModel

from triage_gym.gpu import checkpoint
from triage_gym.sanity.math_env import build_rows, make_env_class, reward_func


class GrpoConfig(BaseModel):
    base_model: str = "Qwen/Qwen3.5-2B"
    init_adapter: str | None = None  # run id of a LoRA to merge into the base first (the SFT warm start)
    output_dir: str = "out/sanity-grpo"
    n_problems: int = 2000  # training problems, from the GSM8K train split
    problem_seed: int = 0
    max_steps: int = 100
    save_steps: int = 25
    num_generations: int = 8
    prompts_per_step: int = 4  # unique problems per optimiser step
    max_completion_length: int = 1024  # total tokens over the whole episode, tool results included
    learning_rate: float = 5e-6
    beta: float = 0.0  # KL weight; 0 follows recent GRPO practice (unverified for this setup)
    lora_r: int = 16
    lora_alpha: int = 32
    vllm_gpu_memory: float = 0.35
    seed: int = 0


def merge_adapter(base: str, adapter_dir: Path, dest: Path) -> str:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.bfloat16)
    merged = PeftModel.from_pretrained(model, str(adapter_dir)).merge_and_unload()
    merged.save_pretrained(dest)
    AutoTokenizer.from_pretrained(base).save_pretrained(dest)
    return str(dest)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("config", type=Path)
    cfg = GrpoConfig.model_validate(yaml.safe_load(ap.parse_args(argv).config.read_text()))
    run_id, repo = os.environ.get("TRIAGE_RUN_ID"), os.environ.get("TRIAGE_HUB_REPO")

    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer

    from triage_gym.sanity.data import load_problems
    from triage_gym.train import make_push_callback, prepare_resume

    out = Path(cfg.output_dir)
    os.environ.setdefault("TENSORBOARD_LOGGING_DIR", str(out / "logs"))
    hub = checkpoint.RealHub() if run_id and repo else None
    resume_from = prepare_resume(hub, repo, run_id, out)
    callbacks = [make_push_callback(hub, repo, run_id, out / "logs")] if hub and repo and run_id else []

    model = cfg.base_model
    if cfg.init_adapter and hub and repo:
        adapter = checkpoint.resume(hub, repo, cfg.init_adapter, out / "init")
        if adapter is None:
            raise SystemExit(f"no checkpoint for init_adapter {cfg.init_adapter!r}")
        model = merge_adapter(cfg.base_model, adapter, out / "merged")
    tokenizer = AutoTokenizer.from_pretrained(cfg.base_model)

    problems = load_problems("train", cfg.n_problems, cfg.problem_seed)
    dataset = Dataset.from_list(build_rows(problems))
    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=reward_func,
        train_dataset=dataset,
        environment_factory=make_env_class(),
        peft_config=LoraConfig(
            r=cfg.lora_r, lora_alpha=cfg.lora_alpha, target_modules="all-linear", task_type="CAUSAL_LM"
        ),
        callbacks=callbacks,
        args=GRPOConfig(
            output_dir=str(out),
            max_steps=cfg.max_steps,
            save_steps=cfg.save_steps,
            per_device_train_batch_size=cfg.num_generations * cfg.prompts_per_step,
            num_generations=cfg.num_generations,
            max_completion_length=cfg.max_completion_length,
            learning_rate=cfg.learning_rate,
            beta=cfg.beta,
            use_vllm=True,
            vllm_mode="colocate",
            vllm_gpu_memory_utilization=cfg.vllm_gpu_memory,
            chat_template_kwargs={"enable_thinking": False},
            seed=cfg.seed,
            logging_steps=1,
            bf16=True,
            report_to=["tensorboard", "mlflow"] if os.environ.get("MLFLOW_TRACKING_URI") else "tensorboard",
        ),
    )
    trainer.train(resume_from_checkpoint=str(resume_from) if resume_from else None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
