"""GRPO on the GSM8K tool environment with TRL's `environment_factory`, resuming from the Hub like `train.py`.

    uv run --extra train python -m triage_gym.sanity.grpo configs/sanity-grpo-qwen35-2b.yaml

Reads TRIAGE_RUN_ID, TRIAGE_HUB_REPO and HF_TOKEN as `train.py` does and reuses its Hub push callback.
`init_adapter` (a checkpoint-repo run id, e.g. the SFT run) is loaded as the trainable LoRA, so GRPO
continues from the SFT model. **Not run yet:** the GRPOConfig names below follow the TRL docs
read in docs/trl-spike.md; expect fixes on the first GPU run.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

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
    problem_offset: int = 1500  # skip the 1500 train problems the SFT data was sampled on
    problems_file: str | None = None  # JSON list of problem ids to keep (see sanity/difficulty.py)
    max_steps: int = 100
    save_steps: int = 25
    num_generations: int = 8
    prompts_per_step: int = 4  # unique problems per optimiser step
    micro_batch: int = 8  # sequences per forward pass; the rest of the step is gradient accumulation
    max_completion_length: int = 1024  # total tokens over the whole episode, tool results included
    learning_rate: float = 5e-6
    beta: float = 0.0  # KL weight; 0 follows recent GRPO practice (unverified for this setup)
    lora_r: int = 16
    lora_alpha: int = 32
    vllm_gpu_memory: float = 0.35
    seed: int = 0
    attn_implementation: str = "sdpa"
    check_kernels: bool = True


def load_with_adapter(base: str, adapter_dir: Path, attn_implementation: str) -> Any:
    """The base model with the SFT adapter loaded as the trainable LoRA, so GRPO continues from it.

    Merging first and saving gave a text-only config that vLLM's Qwen3.5 loader rejected. Loading with
    AutoModelForCausalLM gave text-only parameter names that vLLM's weight sync rejected. So the model class
    is the one named in the config's `architectures`, which is what TRL does when given a model name.
    """
    import torch
    import transformers
    from peft import PeftModel

    architecture = transformers.AutoConfig.from_pretrained(base).architectures[0]
    model = getattr(transformers, architecture).from_pretrained(
        base, torch_dtype=torch.bfloat16, attn_implementation=attn_implementation
    )
    return PeftModel.from_pretrained(model, str(adapter_dir), is_trainable=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("config", type=Path)
    cfg = GrpoConfig.model_validate(yaml.safe_load(ap.parse_args(argv).config.read_text()))
    run_id, repo = os.environ.get("TRIAGE_RUN_ID"), os.environ.get("TRIAGE_HUB_REPO")

    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer

    from triage_gym.gpu.kernels import check_kernels, log_versions
    from triage_gym.sanity.data import load_problems
    from triage_gym.train import make_push_callback, prepare_resume

    log_versions(run_id)
    if cfg.check_kernels:
        check_kernels(cfg.attn_implementation, liger=False)  # TRL's fused LM head replaces Liger's here
    out = Path(cfg.output_dir)
    os.environ.setdefault("TENSORBOARD_LOGGING_DIR", str(out / "logs"))
    hub = checkpoint.RealHub() if run_id and repo else None
    resume_from = prepare_resume(hub, repo, run_id, out)
    callbacks = [make_push_callback(hub, repo, run_id, out / "logs")] if hub and repo and run_id else []

    model: Any = cfg.base_model
    peft_config: LoraConfig | None = LoraConfig(
        r=cfg.lora_r, lora_alpha=cfg.lora_alpha, target_modules="all-linear", task_type="CAUSAL_LM"
    )
    if cfg.init_adapter and hub and repo:
        adapter = checkpoint.resume(hub, repo, cfg.init_adapter, out / "init")
        if adapter is None:
            raise SystemExit(f"no checkpoint for init_adapter {cfg.init_adapter!r}")
        model, peft_config = load_with_adapter(cfg.base_model, adapter, cfg.attn_implementation), None
    tokenizer = AutoTokenizer.from_pretrained(cfg.base_model)

    problems = load_problems("train", cfg.n_problems, cfg.problem_seed, cfg.problem_offset)
    if cfg.problems_file:
        keep = set(json.loads(Path(cfg.problems_file).read_text()))
        problems = [p for p in problems if p["id"] in keep]
        print(f"{len(problems)} problems kept by {cfg.problems_file}")
    dataset = Dataset.from_list(build_rows(problems))
    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=reward_func,
        train_dataset=dataset,
        environment_factory=make_env_class(),
        peft_config=peft_config,
        callbacks=callbacks,
        args=GRPOConfig(
            output_dir=str(out),
            max_steps=cfg.max_steps,
            save_steps=cfg.save_steps,
            per_device_train_batch_size=cfg.micro_batch,
            gradient_accumulation_steps=cfg.num_generations * cfg.prompts_per_step // cfg.micro_batch,
            num_generations=cfg.num_generations,
            max_completion_length=cfg.max_completion_length,
            learning_rate=cfg.learning_rate,
            beta=cfg.beta,
            use_vllm=True,
            vllm_enable_sleep_mode=True,  # frees vLLM's weights and KV cache while the optimiser step runs
            mask_truncated_completions=True,  # runaway episodes get no gradient
            log_completions=True,
            num_completions_to_print=2,
            vllm_mode="colocate",
            vllm_gpu_memory_utilization=cfg.vllm_gpu_memory,
            chat_template_kwargs={"enable_thinking": False},
            seed=cfg.seed,
            model_init_kwargs={"attn_implementation": cfg.attn_implementation},
            logging_steps=1,
            bf16=True,
            report_to=["tensorboard", "mlflow"] if os.environ.get("MLFLOW_TRACKING_URI") else "tensorboard",
        ),
    )
    trainer.train(resume_from_checkpoint=str(resume_from) if resume_from else None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
