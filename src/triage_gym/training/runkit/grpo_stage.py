"""Stage 2: GRPO against the simulated patient, continuing from the SFT adapter (or from the base model).

For each case the agent plays `generations` episodes; each episode's reward is compared with the group's
mean and
the better-than-average behaviour is reinforced. LoRA only. vLLM runs inside this process on the trainer GPU
(colocated, with sleep mode so its memory is freed during the optimiser step). Every `eval_every` steps
the adapter
is played on dev cases through the policy server; the best adapter is kept and training stops after `patience`
evaluations without improvement, when the reward spread has been about zero for 3 steps, or when the time
budget is up.
"""

from __future__ import annotations

import shutil
from typing import Any

from triage_gym.training.runkit import data, servers, tracking
from triage_gym.training.runkit.config import RunConfig
from triage_gym.training.runkit.policy_eval import evaluate, save_transcripts, split_dev, summarise
from triage_gym.training.runkit.run import Run, last_checkpoint, time_budget_callback


def balanced_rows(
    rows: list[dict[str, Any]], dispositions: dict[str, str], seed: int
) -> list[dict[str, Any]]:
    """Shuffle, then interleave the four triage levels so every step sees a similar mix."""
    import random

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


def dev_early_stopping(run: Run, early_cases: list[Any], complete: Any, patience: int) -> Any:
    from openai import OpenAI
    from transformers import TrainerCallback

    cfg = run.cfg
    policy = OpenAI(base_url=cfg.policy_url, api_key="x", timeout=600, max_retries=2)

    class DevEarlyStopping(TrainerCallback):  # type: ignore[misc]
        def __init__(self, min_delta: float = 0.01, std_floor: float = 0.02, std_steps: int = 3) -> None:
            self.min_delta, self.std_floor, self.std_steps = min_delta, std_floor, std_steps
            self.best, self.bad = -1e9, 0
            self.stds: list[float] = []
            self.trainer: Any = None
            self.stopped_for: str | None = None

        def on_log(self, args: Any, state: Any, control: Any, logs: Any = None, **kw: Any) -> None:
            if logs and "reward" in logs:  # one short line per step, never the completion tables
                keys = (
                    "reward",
                    "reward_std",
                    "completions/mean_length",
                    "completions/clipped_ratio",
                    "loss",
                    "grad_norm",
                )
                print(
                    f"step {state.global_step}: " + " ".join(f"{k}={logs[k]:.3g}" for k in keys if k in logs),
                    flush=True,
                )
            if logs and "reward_std" in logs:
                self.stds.append(logs["reward_std"])
                if len(self.stds) >= self.std_steps and max(self.stds[-self.std_steps :]) < self.std_floor:
                    self.stopped_for = f"reward_std < {self.std_floor} for {self.std_steps} steps"
                    control.should_training_stop = True

        def on_step_end(self, args: Any, state: Any, control: Any, model: Any = None, **kw: Any) -> None:
            if cfg.eval_every <= 0 or state.global_step % cfg.eval_every:
                return
            name, path = f"step{state.global_step}", run.out / "grpo" / f"adapter-step{state.global_step}"
            model.save_pretrained(str(path))
            servers.load_adapter(cfg, name, str(path))
            rows = evaluate(
                policy,
                name,
                early_cases,
                complete,
                thinking=cfg.agent_thinking,
                max_tokens=cfg.turn_max_tokens,
                max_failed=cfg.max_failed_episodes,
            )
            s = summarise(rows)
            save_transcripts(run.out / "transcripts" / "grpo-dev.jsonl", rows, name, limit=3)
            servers.unload_adapter(cfg, name)
            self.trainer.log(
                {
                    "dev/reward": s["reward"],
                    "dev/reward_se": s["reward_se"],
                    "dev/correct": s["correct"],
                    "dev/under": s["under"],
                    "dev/red_flag_recall": s["red_flag_recall"],
                    "dev/truncated": s["truncated"],
                    "dev/no_decision": s["no_decision"],
                }
            )
            print(f"[early-stop] step {state.global_step} dev {s}", flush=True)
            if s["reward"] > self.best + self.min_delta:
                self.best, self.bad = s["reward"], 0
                shutil.rmtree(run.out / "grpo" / "best", ignore_errors=True)
                shutil.copytree(path, run.out / "grpo" / "best")
            else:
                self.bad += 1
                if self.bad >= patience:
                    self.stopped_for = f"dev reward did not improve for {patience} evals"
                    control.should_training_stop = True
            shutil.rmtree(path, ignore_errors=True)

    return DevEarlyStopping()


def backup_callback(run: Run) -> Any:
    from transformers import TrainerCallback

    class GrpoBackup(TrainerCallback):  # type: ignore[misc]
        # added after DevEarlyStopping, so each dev eval and best-adapter copy is on disk when this runs
        def on_step_end(self, args: Any, state: Any, control: Any, **kw: Any) -> None:
            if run.cfg.eval_every > 0 and state.global_step % run.cfg.eval_every == 0:
                run.backup(f"grpo step {state.global_step}")

        def on_save(self, args: Any, state: Any, control: Any, **kw: Any) -> None:
            run.backup(f"grpo checkpoint {state.global_step}")

    return GrpoBackup()


def grpo_config(cfg: RunConfig, run: Run, report_to: list[str], from_sft: bool) -> Any:
    from trl import GRPOConfig

    return GRPOConfig(
        output_dir=str(run.out / "grpo"),
        max_steps=cfg.steps,
        save_steps=cfg.save_every,
        save_total_limit=2,
        per_device_train_batch_size=1,  # one sequence per forward pass
        gradient_accumulation_steps=cfg.generations * cfg.prompts_per_step,
        num_generations=cfg.generations,
        max_completion_length=cfg.max_completion,
        learning_rate=cfg.learning_rate,
        scale_rewards=cfg.scale_rewards,
        beta=0.0,  # no KL penalty to the base model
        use_vllm=True,
        vllm_mode="colocate",  # vLLM inside this process, on the trainer GPU
        vllm_gpu_memory_utilization=cfg.vllm_gpu_memory,
        vllm_enable_sleep_mode=True,  # frees vLLM memory in the optimiser step (the step-4 OOM)
        vllm_max_model_length=cfg.max_completion
        + 2048,  # prompt + episode; the default needs more KV cache than fits
        mask_truncated_completions=cfg.mask_truncated,  # True: episodes cut off by the cap get no gradient
        chat_template_kwargs={"enable_thinking": cfg.agent_thinking},
        model_init_kwargs=None if from_sft else {"attn_implementation": "sdpa", "dtype": cfg.dtype},
        fp16=cfg.precision == "fp16",
        bf16=cfg.precision == "bf16",
        gradient_checkpointing=True,
        log_completions=False,  # TRL prints a huge table per step otherwise; we print one line per step
        logging_steps=1,
        seed=cfg.seed,
        report_to=report_to,
    )


def main(run: Run) -> None:
    import os

    import torch
    from datasets import Dataset
    from peft import LoraConfig, PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from triage_gym.envs.rl_tools import parallel_trainer_cls
    from triage_gym.envs.trl_env import build_rl_rows, make_env_class, rollout_logging_reward

    cfg = run.cfg
    from_sft = cfg.continue_from_sft and cfg.sft
    if from_sft and not (run.out / "sft" / "best" / "DONE").exists():
        raise SystemExit(
            "continue_from_sft needs a finished SFT in this run: run scripts/sft.py first "
            "(or set continue_from_sft=false)"
        )
    servers.start(
        cfg, servers.sim_roles(cfg, ["sim", "policy"] if cfg.eval_every > 0 else ["sim"]), servers.folder(cfg)
    )
    complete = servers.make_complete(cfg)
    complete("Reply with the word ok.", 0.0, 5)  # fail now if the simulator is unreachable

    train_cases = data.load_split(cfg, "train")
    dev = data.load_split(cfg, "dev")
    early_cases, _ = split_dev(dev, cfg.early_n, cfg.final_n)
    rows = build_rl_rows(
        train_cases,
        max_questions=cfg.max_questions,
        prompt="zero_shot",
        seed=0,
        question_budget=tuple(cfg.question_budget) if cfg.question_budget else None,  # type: ignore[arg-type]
        remind=cfg.turn_reminder,
    )
    rows = balanced_rows(rows, {c.id: c.disposition.value for c in train_cases}, seed=cfg.seed)
    os.environ["TENSORBOARD_LOGGING_DIR"] = str(run.out / "tensorboard")

    report_to = ["tensorboard"]
    if tracking.start(run, {"model": cfg.model, "stage": "grpo"}):
        import mlflow

        mlflow.log_params(
            {
                f"grpo_{k}": v
                for k, v in {
                    "steps": cfg.steps,
                    "generations": cfg.generations,
                    "max_completion": cfg.max_completion,
                    "eval_every": cfg.eval_every,
                    "thinking": cfg.agent_thinking,
                    "from_sft": from_sft,
                }.items()
            }
        )
        report_to.append("mlflow")

    policy_model: Any = cfg.model
    if from_sft:  # reopen the SFT adapter as the trainable GRPO policy
        base = AutoModelForCausalLM.from_pretrained(
            cfg.model, dtype=getattr(torch, cfg.dtype), attn_implementation="sdpa"
        )
        policy_model = PeftModel.from_pretrained(base, str(run.out / "sft" / "best"), is_trainable=True)
    print("GRPO policy:", "SFT adapter, trainable" if from_sft else "base model + fresh LoRA", flush=True)

    early = dev_early_stopping(run, early_cases, complete, cfg.patience)
    trainer = parallel_trainer_cls()(
        model=policy_model,
        processing_class=AutoTokenizer.from_pretrained(cfg.model),
        reward_funcs=rollout_logging_reward(
            run.out / "transcripts" / "grpo-train.jsonl", cfg.max_completion, cfg.rollout_log_every
        ),
        train_dataset=Dataset.from_list(rows),
        environment_factory=make_env_class(train_cases, complete),
        peft_config=None
        if from_sft
        else LoraConfig(
            r=cfg.lora_r, lora_alpha=2 * cfg.lora_r, target_modules="all-linear", task_type="CAUSAL_LM"
        ),
        args=grpo_config(cfg, run, report_to, from_sft),
    )
    early.trainer = trainer
    trainer.add_callback(early)
    trainer.add_callback(backup_callback(run))
    trainer.add_callback(time_budget_callback(run))
    try:
        trainer.train(resume_from_checkpoint=last_checkpoint(run.out / "grpo"))
        trainer.save_model(str(run.out / "grpo" / "final"))
    except BaseException as e:  # includes KeyboardInterrupt (the Stop button)
        print(f"[training] stopped early: {type(e).__name__}: {e}", flush=True)
        try:
            trainer.save_model(str(run.out / "grpo" / "interrupted"))
        except Exception as e2:
            print("[training] could not save the adapter:", e2, flush=True)
        tracking.end("FAILED")
        raise
    finally:
        run.backup("grpo training end (finished, crashed or interrupted)")
    print("training ended:", early.stopped_for or "reached steps", flush=True)
    tracking.end()
