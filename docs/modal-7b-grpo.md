# Plan: one end-to-end GRPO run of an 8B model on Modal

Goal (set 2026-11-30): by Thursday 2026-12-03, one short GRPO run of Qwen3-8B (LoRA, vLLM rollouts) on the triage environment on one Modal H100,
with the training reward curve, a before/after score on dev cases, and a writeup that says what worked and what had to be fixed.
Output quality matters less than showing the whole loop on a real problem. Same scripts as the 1.7B runs (`scripts/pipeline.py`, `configs/run-*.yaml`); only the config and the Modal job differ.

**Status (2026-12-01): this plan was run; measured results are in `docs/modal-8b-grpo-results.md`.** Step time was about 35 s (estimate below: 1.5 to 3 min) and the full run cost about $5. The estimate tables below are the original, unmeasured ones.

## Why this setup
- **Model: Qwen3-8B.** Same family and chat template as the 1.7B runs (thinking off, `enable_thinking=false`), so no new code paths. Qwen2.5-7B would need its own template handling. 8B is the largest that fits one 80 GB card with room to spare.
- **GPU: one H100 ($3.95/h).** On one card live: the trainer (8B bf16 weights 16.4 GB, LoRA, gradient checkpointing, one sequence per pass), vLLM inside the trainer process (`vllm_gpu_memory: 0.30` of 80 GB, slept during the optimiser step) and the 1.7B simulator as a second vLLM server (`0.12`).
  Rough fit: 24 + 10 + trainer (16.4 + activations about 15) is about 66 to 72 GB. Tight enough that the smoke test must show peak memory. An A100-80GB ($2.50/h) fits the same way but decodes and trains slower; per episode it is about as expensive, so the H100 finishes sooner.
- **No dev eval during training** (`eval_every: 0`): a third vLLM holding the 8B policy does not fit next to the other two. Base vs tuned is scored by `scripts/eval.py` after training, which the pipeline runs as its last stage.
- **No SFT stage**, thinking off, as agreed for first trials. LoRA r=16, lr 1e-5, 8 generations x 2 prompts = 16 episodes per step.

## Estimate (unmeasured)
Per step, 16 episodes of up to 11 questions:

| part | estimate | basis |
|---|---|---|
| rollouts | 40 to 90 s | about 10 sequential turns; each turn is an 8B decode of about 100 tokens plus two simulator calls on the 1.7B server |
| optimiser step (fwd+bwd, about 40k tokens) | 20 to 60 s | 2.6e15 FLOP is 8 s at 35% utilisation of an H100; batch size 1 per pass and gradient checkpointing make real runs several times slower |
| LoRA weight sync, vLLM sleep and wake | 10 to 20 s | |
| **step** | **about 1.5 to 3 min, pessimistic 5 min** | for comparison: Qwen3.5-2B GSM8K on an L40S took 70 to 110 s per step (`docs/sanity-gsm8k.md`); the Kaggle T4 smoke took 850 s per step |

| item | hours | cost at $3.95/h |
|---|---|---|
| smoke test: image build (CPU, not GPU time), 8B download (about 16 GB, cached in the `triage-hf-cache` volume), 2 GRPO steps, 8-case eval | 0.4 to 0.6 | $1.6 to $2.4 |
| full run, 40 steps | 1.0 to 3.3 | $4 to $13 |
| start-up (loading 8B, vLLM warm-up, simulator) | 0.15 | $0.6 |
| final eval, base and tuned, 60 dev cases each | 0.3 to 0.5 | $1.2 to $2 |
| **expected total** | about 2 to 4.5 | **$7 to $18** |

Guard numbers (worst case, 1.25 margin on the GPU price): smoke $4.94 + full $19.75 = $24.69, just under the $25 line. The full job's `timeout` is 4 h, and the run stops itself and backs up at `time_budget_h: 3.3`.
If the smoke test shows a step above about 6 min, the full run drops to `steps=20` and says so; if the 8B does not fit in memory at all, the fallback is Qwen3-4B (same config, `model` changed), documented as such.

## Budget
- `modal billing summary` on 2026-11-30 read **$29.87 metered, $0 billed** for November (credits applied $25.83, free storage and egress allowance the rest). So no GPU job starts before the credit resets on 1 December; the first job is the smoke test after that.
- The ledger in `~/.triage-gym/quota.json` overstates real spend about 2x and is not shared between threads. Before each job: `modal billing summary` and compare with the ledger.
- Guard change (this PR): `A100-80GB` and `H100` are now allowed, with their own limit of 4.5 h and $22 worst case per job. Everything else, including the $25 monthly cap, is unchanged. Tests updated.

## Steps
1. After the reset: `modal billing summary` (expect near $0). Submit `configs/modal-jobs/grpo-8b-smoke.json` with `python -m triage_gym.gpu submit`. Read the log: peak GPU memory, seconds per step, whether the simulator and LoRA sync work with an 8B policy, whether any episodes are cut off at 3,072 tokens.
2. Fix what breaks, update the step-time numbers in this file.
3. Submit `configs/modal-jobs/grpo-8b-full.json` (steps adjusted to the measured step time) if the corrected estimate stays under the budget; if not, ask Niall before going over about $25.
4. Writeup (`docs/modal-8b-grpo-results.md`, then a blog post draft for Niall to write up): reward curve from MLflow, base vs tuned dev scores with standard errors, problems found and how each was resolved, cost per step and total, and what was not tested (one seed, dev not held-out, labels not clinician-reviewed).

## Open points
- The 1.7B thread may change reward or episode settings (PR #35: shorter episodes, truncation handling). This config uses main as it is today; merge those before the full run if they land.
- Versions in `configs/modal-jobs/*.json` follow `uv.lock` (vllm 0.32.0, trl 1.16.0, transformers 5.19.0, peft 0.21.2). The memory notes mention a TRL patch in `rl_tools.py` that asserts exact TRL source; the smoke test will show whether the pinned version satisfies it.
