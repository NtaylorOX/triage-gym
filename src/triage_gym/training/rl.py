"""GRPO on the triage environment, from the base model, with the simulator on a remote vLLM endpoint.

    python -m triage_gym.training.rl configs/triage-grpo-qwen35-2b.yaml            (older, GRPO only)
    python -m triage_gym.training.rl --config configs/run-modal-l40s-8b-sim.yaml   (the shared recipe)

With `--config` this is Modal's entry to the same recipe Kaggle runs: SFT warm start, GRPO with dev
evaluation and early stopping, final evaluation. The stages are the `triage_gym.training.runkit` functions
(one implementation of the recipe, one YAML schema, `RunConfig`); this module only chooses how they are
launched here (`--stage sft|grpo|eval|all`, default all, each stage its own process). Everything below is
the older GRPO-only path with a remote Qwen3-30B simulator, kept for its configs.

The matcher and the patient simulator are one Qwen3-30B-A3B server (gpu/vllm_serve.py, deployed on Modal),
reached with `MODAL_BASE_URL` and `MODAL_API_KEY`. TRL's tool loop is patched to run all `ask` calls of a
round in parallel (rl_tools.py). Recipe follows the GSM8K check (docs/sanity-gsm8k.md): LoRA, no SFT,
tool_choice auto (the default for TRL rollouts), SDPA + flash-linear-attention, mask truncated episodes.
`max_minutes` ends training cleanly (with a checkpoint) before the job timeout, so the evaluation that
follows in the same job always runs.
"""

from __future__ import annotations

import argparse
import os
import random
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel

from triage_gym.core.episode import Complete
from triage_gym.gpu import checkpoint
from triage_gym.training.live import report_to

SIMULATOR_MODEL = "Qwen/Qwen3-30B-A3B-FP8"


class RlConfig(BaseModel):
    base_model: str = "Qwen/Qwen3.5-2B"
    output_dir: str = "out/triage-grpo"
    cases_dir: str = "cases/train"  # never cases/heldout or cases/heldout-controls
    n_cases: int | None = None
    max_steps: int = 30
    save_steps: int = 5
    max_minutes: float = 75.0
    num_generations: int = 8
    prompts_per_step: int = 8
    micro_batch: int = 4
    max_completion_length: int = 4096  # tokens over the whole episode, patient replies included
    learning_rate: float = 1.0e-5
    beta: float = 0.0
    lora_r: int = 16
    lora_alpha: int = 32
    vllm_gpu_memory: float = 0.35
    max_questions: int = 11
    prompt: str = "zero_shot"
    seed: int = 0
    attn_implementation: str = "sdpa"
    check_kernels: bool = True
    # Kaggle 2xT4 setup: the policy is rolled out by a separate `trl vllm-serve` process on the other GPU,
    # and T4s have no bfloat16, so train with fp16 autocast over fp32 master weights.
    vllm_mode: str = "colocate"  # "colocate" or "server"
    vllm_server_base_url: str | None = None
    simulator_model: str = SIMULATOR_MODEL
    bf16: bool = True
    gradient_checkpointing: bool = True


def remote_complete(base_url: str, api_key: str, model: str = SIMULATOR_MODEL) -> Complete:
    """A `Complete` over an OpenAI-compatible endpoint (the Modal vLLM simulator)."""
    from openai import OpenAI

    client = OpenAI(base_url=base_url, api_key=api_key, timeout=120, max_retries=6)

    def complete(prompt: str, temperature: float, max_tokens: int) -> str:
        r = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return r.choices[0].message.content or ""

    return complete


def wait_for_simulator(base_url: str, api_key: str, timeout: float = 1200) -> None:
    """Poll the simulator's /models until it answers; a cold Modal start takes 5 to 10 minutes."""
    import urllib.request

    deadline = time.time() + timeout
    while True:
        try:
            req = urllib.request.Request(f"{base_url}/models", headers={"Authorization": f"Bearer {api_key}"})
            if urllib.request.urlopen(req, timeout=60).status == 200:
                return
        except Exception as e:
            if time.time() > deadline:
                raise TimeoutError(f"simulator at {base_url} did not come up: {e}") from e
        time.sleep(15)


def balanced_rows(
    rows: list[dict[str, Any]], dispositions: dict[str, str], seed: int
) -> list[dict[str, Any]]:
    """Shuffle, then interleave the four dispositions so every step sees a similar mix."""
    rng = random.Random(seed)
    by: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by.setdefault(dispositions[r["case_id"]], []).append(r)
    for v in by.values():
        rng.shuffle(v)
    out: list[dict[str, Any]] = []
    while any(by.values()):
        for k in sorted(by):
            if by[k]:
                out.append(by[k].pop())
    return out


def time_budget(minutes: float, clock: Callable[[], float] = time.monotonic) -> Any:
    from transformers import TrainerCallback

    start = clock()

    class TimeBudget(TrainerCallback):  # type: ignore[misc]
        def on_step_end(self, args: Any, state: Any, control: Any, **kw: Any) -> Any:
            if clock() - start > minutes * 60:
                print(
                    f"TIME BUDGET {minutes} min reached at step {state.global_step}: saving and stopping",
                    flush=True,
                )
                control.should_save = True
                control.should_training_stop = True
            return control

    return TimeBudget()


def shared_main(argv: list[str]) -> int:
    """The shared recipe (`runkit` stages) from a `RunConfig` YAML given with `--config`."""
    from triage_gym.training.runkit import cli

    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--stage", choices=[*cli.STAGES, "all"], default="all")
    a, rest = ap.parse_known_args(argv)
    doc = __doc__ or ""
    if a.stage == "all":
        return cli.pipeline(
            doc, lambda s: [sys.executable, "-m", "triage_gym.training.rl", "--stage", s], rest
        )
    return cli.run_stage(a.stage, doc, rest)


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if "--config" in args:
        return shared_main(args)
    ap = argparse.ArgumentParser()
    ap.add_argument("config", type=Path)
    cfg = RlConfig.model_validate(yaml.safe_load(ap.parse_args(args).config.read_text()))
    if "heldout" in cfg.cases_dir:
        raise SystemExit("held-out cases must never be used for training")
    run_id, repo = os.environ.get("TRIAGE_RUN_ID"), os.environ.get("TRIAGE_HUB_REPO")

    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoTokenizer
    from trl import GRPOConfig

    from triage_gym.core.cases import load_cases
    from triage_gym.envs.rl_tools import parallel_trainer_cls
    from triage_gym.envs.trl_env import build_rl_rows, make_env_class, reward_func
    from triage_gym.gpu.kernels import check_kernels, log_versions
    from triage_gym.training.train import make_push_callback, prepare_resume

    log_versions(run_id)
    if cfg.check_kernels:
        check_kernels(cfg.attn_implementation, liger=False)
    out = Path(cfg.output_dir)
    os.environ.setdefault("TENSORBOARD_LOGGING_DIR", str(out / "logs"))
    hub = checkpoint.RealHub() if run_id and repo else None
    resume_from = prepare_resume(hub, repo, run_id, out)
    callbacks = [make_push_callback(hub, repo, run_id, out / "logs")] if hub and repo and run_id else []
    callbacks.append(time_budget(cfg.max_minutes))

    cases = load_cases(Path(cfg.cases_dir))
    if cfg.n_cases:
        cases = cases[: cfg.n_cases]
    rows = build_rl_rows(cases, max_questions=cfg.max_questions, prompt=cfg.prompt, seed=cfg.seed)
    rows = balanced_rows(rows, {c.id: c.disposition.value for c in cases}, cfg.seed)
    print(f"{len(rows)} training rows from {cfg.cases_dir}", flush=True)
    os.environ.setdefault("MODAL_API_KEY", os.environ.get("VLLM_API_KEY", ""))
    wait_for_simulator(os.environ["MODAL_BASE_URL"], os.environ["MODAL_API_KEY"])
    complete = remote_complete(os.environ["MODAL_BASE_URL"], os.environ["MODAL_API_KEY"], cfg.simulator_model)
    complete("Reply with the word ok.", 0.0, 5)  # fail now if the simulator is unreachable

    trainer_cls = parallel_trainer_cls()
    trainer = trainer_cls(
        model=cfg.base_model,
        processing_class=AutoTokenizer.from_pretrained(cfg.base_model),
        reward_funcs=reward_func,
        train_dataset=Dataset.from_list(rows),
        environment_factory=make_env_class(cases, complete),
        peft_config=LoraConfig(
            r=cfg.lora_r, lora_alpha=cfg.lora_alpha, target_modules="all-linear", task_type="CAUSAL_LM"
        ),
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
            vllm_enable_sleep_mode=cfg.vllm_mode == "colocate",
            mask_truncated_completions=True,
            log_completions=True,
            num_completions_to_print=2,
            vllm_mode=cfg.vllm_mode,
            vllm_server_base_url=cfg.vllm_server_base_url,
            vllm_gpu_memory_utilization=cfg.vllm_gpu_memory,
            chat_template_kwargs={"enable_thinking": False},
            seed=cfg.seed,
            model_init_kwargs={
                "attn_implementation": cfg.attn_implementation,
                **({} if cfg.bf16 else {"dtype": "float32"}),
            },
            logging_steps=1,
            gradient_checkpointing=cfg.gradient_checkpointing,
            bf16=cfg.bf16,
            fp16=not cfg.bf16,
            report_to=report_to(),
        ),
    )
    trainer.train(resume_from_checkpoint=str(resume_from) if resume_from else None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
