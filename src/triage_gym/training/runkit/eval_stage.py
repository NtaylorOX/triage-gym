"""Stage 3: base vs SFT vs SFT+GRPO on dev cases held back from training and from early stopping.

Needs the policy server (base model, LoRA loading) and the simulator. Writes `eval-<name>.json` per model
into the run
folder, logs the numbers to MLflow, and backs everything up. Never touches the sealed held-out set.
"""

from __future__ import annotations

import json
from typing import Any

from triage_gym.training.runkit import data, servers, tracking
from triage_gym.training.runkit.policy_eval import (
    case_se,
    evaluate,
    save_transcripts,
    split_dev,
    summarise,
    without_transcripts,
)
from triage_gym.training.runkit.run import Run


def main(run: Run) -> dict[str, dict[str, float]]:
    from openai import OpenAI

    cfg = run.cfg
    servers.start(cfg, servers.sim_roles(cfg, ["sim", "policy"]), servers.folder(cfg))
    complete = servers.make_complete(cfg)
    _, final_cases = split_dev(data.load_split(cfg, "dev"), cfg.early_n, cfg.final_n)
    policy = OpenAI(base_url=cfg.policy_url, api_key="x", timeout=600, max_retries=2)

    want = set(cfg.eval_only) if cfg.eval_only else {"base", "sft", "tuned"}
    models: list[tuple[str, str]] = [("base", "base")] if "base" in want else []
    if "sft" in want and (run.out / "sft" / "best" / "DONE").exists():
        servers.load_adapter(cfg, "sft", str(run.out / "sft" / "best"))
        models.append(("sft", "sft"))
    best = run.out / "grpo" / "best"
    final = run.out / "grpo" / "final"
    grpo_dir = best if best.is_dir() else final if final.is_dir() else None
    if "tuned" in want and grpo_dir is not None:
        print("evaluating GRPO adapter from", grpo_dir, flush=True)
        servers.load_adapter(cfg, "tuned", str(grpo_dir))
        models.append(("sft_grpo" if cfg.sft else "grpo", "tuned"))

    results: dict[str, dict[str, float]] = {}
    tracked = tracking.start(run, {"model": cfg.model, "stage": "eval"})
    stem = f"eval-{cfg.eval_tag}-" if cfg.eval_tag else "eval-"
    for name, served in models:
        rows: list[dict[str, Any]] = []
        per_seed: list[dict[str, float]] = []
        for seed in range(cfg.eval_seeds):
            got = evaluate(
                policy,
                served,
                final_cases,
                complete,
                thinking=cfg.agent_thinking,
                max_tokens=cfg.turn_max_tokens,
                max_failed=cfg.max_failed_episodes,
                seed=seed,
            )
            per_seed.append(summarise(got))
            rows += [{**r, "seed": seed} for r in got]
        results[name] = {**summarise(rows), "case_se": case_se(rows)}
        (run.out / f"{stem}{name}.json").write_text(
            json.dumps(
                {"summary": results[name], "per_seed": per_seed, "episodes": without_transcripts(rows)},
                indent=1,
            )
        )
        save_transcripts(run.out / "transcripts" / f"final-{cfg.eval_tag or 'eval'}-{name}.jsonl", rows, name)
        print(name, results[name], "per seed reward:", [s["reward"] for s in per_seed], flush=True)
    if tracked:
        import mlflow

        mlflow.log_metrics({f"final/{n}_{k}": v for n, r in results.items() for k, v in r.items()})
        for n in results:
            mlflow.log_artifact(str(run.out / f"{stem}{n}.json"))
        tracking.end()
    run.backup("final eval")
    return results
