# Sanity check: does our training stack improve a small model on a known task?

Task: GSM8K with two tools, `calculate(expression)` and `submit(answer)`: multi-turn, tool-calling, verifiable reward.
It runs through the same code paths as triage: `train.py` (LoRA SFT on assistant turns), TRL `GRPOTrainer(environment_factory=...)`,
vLLM serving with LoRA, Inspect eval, Hub checkpoints and trace upload. Code: `src/triage_gym/sanity/`, configs `configs/sanity-*.yaml`.
Model: Qwen3.5-2B, thinking off, LoRA r16. Test: 500 GSM8K test problems (seed 0), one episode each, SE about 2.2 points.

| Stage | Test accuracy | Note |
|---|---|---|
| Base | 34.8% (±2.1) | 20 of 500 never submitted |
| SFT (rejection sampling) | **45.6% (±2.2)** | 1,121 correct self-sampled episodes from 716 train problems, 2 epochs |
| SFT + GRPO (60 steps) | 35.2% (±2.1) | reward on unseen train problems 0.49 to 0.56, no clear trend |

Published references (community model cards, not peer reviewed, **unverified**): Qwen2.5-1.5B about 35% to about 74% after GRPO
(130 steps); Qwen3.5-0.8B 52% to 58% after GRPO. No published 2B before/after was found.

## What this shows
- **SFT half: proven.** +10.8 points on the same 500 problems (about 3.5 standard errors of the difference), with `train.py`.
- **RL half: not proven.** GRPO ran end to end (vLLM colocate, tool environment, Hub checkpoints), but did not improve and the final
  adapter scored no better than base. This is a failed attempt of our GRPO setup, not evidence about RL in general.

## Likely problems (not tested)
- About half of training episodes were clipped at the 1536-token cap (`completions/clipped_ratio` 0.47 to 0.60), so reward was
  often 0 from truncation. In the Inspect eval almost every episode submits. Training transcripts were not saved, so the cause is unknown.
- Learning rate 5e-6 for a LoRA is low, grad norm about 0.03, 60 steps is short, and each step has only 4 problems x 8 samples.
- The eval adapter is the last GRPO checkpoint loaded by vLLM LoRA; it scoring close to base (rather than SFT) is odd and should be
  checked (adapter really started from SFT? served adapter applied?).

## Cost (estimates, not checked against Modal billing)
Gen + SFT + eval in October about $2 to $3 on L4; November: three GRPO smoke attempts, one OOM, one full 60-step L40S run, about $7 worst case.

## Fixes made on the way (Qwen3.5 + vLLM + TRL)
Set `VLLM_USE_FLASHINFER_SAMPLER=0` (no nvcc in the image). Do not merge-and-save the SFT adapter (text-only config rejected by vLLM);
load the model with the class named in the config's `architectures` so weight names match vLLM's sync. L40S needs micro-batch 8 at 1536 tokens.

## Analysis of the GRPO failure (2026-11-03, from existing logs only; no new spend)
Sources: Inspect logs `sanity-base/sft/grpo` and `sanity-train` (Hub traces dataset), `data/sanity-rft.jsonl`, GRPO TensorBoard scalars.

**What the data say**
1. **The SFT gain is real.** Paired on the same 500 problems: base wrong to SFT right 86, base right to SFT wrong 32 (clearly more than chance).
   SFT episodes are short and clean: 110 output tokens on average (max 409), every model call ends in a tool call, none invalid.
2. **No chain of thought anywhere.** Assistant text is empty in every turn of every log and in all 1,121 SFT rows; the model only calls tools
   (the eval forces `tool_choice=any`). That caps what this task can show and is why base is only 35%.
3. **Rollouts during GRPO do not look like eval episodes.** From step 1 about half the completions hit the cap (`clipped_ratio` 0.19 to 0.84, mean 0.52),
   even the terminated ones average about 790 tokens against about 110 in eval, and about 30 tool calls per rollout against about 3.5 turns in eval.
   The reward (mean 0.47) matches the SFT eval accuracy (0.456), so the policy answers as well as SFT and the vLLM weight sync works.
   The extra length is therefore after the answer.
4. **Cause (strong inference).** Every SFT row ends with the `submit` tool result; there is no final assistant turn. The Inspect solver stops there. TRL's loop does not:
   it generates again after "Answer recorded." and only stops when the model emits no tool call. The SFT model never learned to stop, so it keeps calling tools until the cap.
   The reward is set at the first submit, so none of this is penalised, yet all those tokens are trained on.
5. **GRPO then made it worse.** The final adapter, served with the eval's solver, hit `max_tokens` (about 7.6k tokens, empty parsed output) on 172 of 1,332 model calls,
   where SFT had none (131 of 500 episodes have an invalid turn; mean output 2,711 tokens, max 45,540). Accuracy 35.2%, no better than base.
6. **Zero-variance groups.** `frac_reward_zero_std` averages 0.50 (4 problems x 8 samples), so on average only about 2 problems per step carry any gradient.
7. **Contamination.** Test is disjoint from train. The GRPO run used train problems 1500 onward, disjoint from the SFT data. Only the smoke test (rewards up to 0.97) reused SFT problems.

**Why the length cap exists.** `max_completion_length` bounds all tokens of an episode, tool results included. It is mostly memory: Qwen3.5's vocabulary is about 250k tokens (unverified),
so fp32 logits cost roughly 1.5 GB per 1,536-token sequence; 32 sequences ran out of memory on the 44 GB L40S, hence micro-batch 8. Longer caps also cost time per step (70 s now).
It is not the real constraint here: a correct episode needs 100 to 400 tokens, so 512 would do and be cheaper once the model stops after submitting.

**Recommended fixes, in order**
1. Teach the model to stop: add a final assistant turn (for example "Done.") after the `submit` result in the SFT data, regenerate, retrain (about $1 on L4).
2. Set `mask_truncated_completions=True` in `GRPOConfig` (name unverified) and give a small negative reward when no answer was submitted, so runaway output is penalised.
3. Save rollouts (`log_completions`, or write transcripts) so this does not need inference from scalars.
4. Cut zero-variance groups: raise prompts per step (16 x 8), keep only train problems where the SFT model passes some but not all samples, and raise the LoRA learning rate (2e-5).
5. Cap at 512 tokens after step 1, which also speeds steps up.
6. Optional: let the model write reasoning text before calling tools, which lifts the ceiling.
A second GRPO run is about $3 to $4 (L40S); the SFT redo about $1.

## Kernels (2026-11-03)
Decision: no compiled kernel wheels in our images.
- **Full attention layers:** `attn_implementation="sdpa"`. PyTorch's scaled-dot-product attention already dispatches to a FlashAttention-2-based kernel on sm80+ GPUs (L4, L40S); the startup check reads `torch.backends.cuda.flash_sdp_enabled()`.
  Qwen3.5 has only a quarter of its layers as full attention, so a separate `flash-attn` build would add little.
- **Gated delta-net layers:** `flash-linear-attention` (Triton, no compile), required by `gpu/kernels.py`; the run fails at start without it.
- **Liger kernels:** `liger-kernel` (Triton) for SFT via `use_liger_kernel`. GRPO already uses TRL's fused chunked LM head, so Liger is off there.
- **`causal-conv1d`:** needs a compiled wheel; only reported as a slow fallback by the check, not fatal.
- **Why not flash-attn (Modal's `install_flash_attn` recipe):** it pins torch 2.6.0 and Python 3.13 to match one prebuilt wheel. vLLM and Qwen3.5 need a newer torch (CUDA 13 here), and GRPO colocates vLLM with training in one environment, so that pin cannot be used. Source builds failed twice (CUDA 12.4 nvcc vs CUDA 13 torch; no C++ compiler).
- Each run prints a `KERNELS {...}` JSON line at start; copy it into the experiment log entry for the run. Runs before 2026-11-03 used the slow fallback for both fla and causal-conv1d.

## Correction (2026-11-03): the 34.8% baseline was handicapped by forced tool calls
Every eval and every data-sampling run above used `tool_choice=any`, which forces a tool call on every turn. The model then never writes reasoning text
(0 assistant characters per episode), so base scored 34.8%. With `tool_choice=auto`, as in TRL's rollout loop, the same base model writes reasoning
before calling the tools and scores far higher. Same 300 test problems, today's serving stack:

| Model | tool_choice | Accuracy | Notes |
|---|---|---|---|
| Base | auto | **70.9%** (±2.7) | about 2,800 characters of reasoning per episode; 11 of 300 errored |
| SFT v1 | auto | 43.7% (±2.9) | trained on tool-call-only rows; no reasoning; never stops after submit (1 of 292) |
| SFT v2 (stop turn) | auto | 44.3% (±2.9) | stops after submit in 298 of 298 |
| GRPO from base (checkpoint-40 of 50) | auto | **80.0%** (±2.4) | 285 scored, 15 of 300 errored (generation errors; base had 11); 76.0% vs 68.3% if errors count as wrong |
| Base / SFT / GRPO | any | 34.8 / 45.6 / 35.2% | handicapped baseline; on today's stack `any` also produced runaway generations |

So the earlier "SFT 34.8 to 45.6" was not an improvement: the rejection-sampled rows came from forced tool-call-only episodes, so SFT taught the model to skip reasoning.
Against the fair baseline SFT lost about 27 points. What does hold: SFT, LoRA serving, GRPO training and the Inspect eval all run end to end, and the stop-turn fix works.
The GRPO v1 comparison is also void (it started from SFT v1 and was scored with forced tool calls).
Not isolated: whether the runaway generations under `tool_choice=any` come from a vLLM version change; versions were not logged before 2026-11-03 (they are now, in `versions.txt` next to each eval log).

## GRPO from base, tool_choice auto (2026-11-03)
GRPO straight from Qwen3.5-2B (no SFT), LoRA, 8 prompts x 8 samples per step, lr 1e-5, cap 3072 tokens, problems filtered to mixed pass rate (0.2 to 0.8 over 4 samples) from 1,000 train problems, SDPA + flash-linear-attention, on an L40S.
Train reward rose from about 0.5 (steps 1 to 10) to about 0.55 to 0.83 (steps 35 to 49), noisy. The job reached step 49 and hit its 2 h timeout before the final eval, so checkpoint-40 was scored in a separate A10 job (same 300 test problems, auto tool choice): **80.0% vs 70.9% base**, +9 points (about 2.5 SE of the difference). One run, one seed.
Caveats: not the last checkpoint; TRL ends an episode on the first text-only reply while the eval gives a reminder turn; thinking mode is off in both training and eval; causal-conv1d unavailable (slow fallback); package versions are logged, not pinned.
Logs: `NTaylor/triage-gym-traces`, run id `sanity-grpo-base`; checkpoints `runs/sanity-grpo-base/`.
