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
