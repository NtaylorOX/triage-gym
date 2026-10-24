# Held-out baselines and first SFT (2026-10-24)

60 Mount Sinai vignettes (`cases/heldout`, sealed: never trained or tuned on), 2 epochs each (120 episodes), plain persona,
no pressure, tool protocol, `checklist` prompt, `max_turns=12`, reward v2. Simulator and matcher: Qwen3-30B-A3B-FP8 on
Modal (the same model that produced the training episodes). Mean (standard error). Logs are in `logs/` (git-ignored).
Red-flag recall rests on tags Claude assigned and no clinician reviewed: **provisional**.

| agent | reward | correct | undertriage | overtriage | red-flag recall | questions |
|---|---|---|---|---|---|---|
| always urgent (floor) | 0.52 | 0.63 | 0.07 | 0.30 | n/a | 0 |
| always emergency (floor) | 0.43 | 0.47 | 0.00 | 0.53 | n/a | 0 |
| Qwen3-0.6B | -0.95 (0.15) | 0.27 (0.05) | 0.56 (0.06) | 0.09 (0.04) | 0.38 (0.06) | 4.5 |
| **Qwen3-0.6B + SFT** | 0.05 (0.13) | 0.63 (0.05) | 0.23 (0.05) | 0.12 (0.04) | 0.47 (0.06) | 7.6 |
| Qwen3-1.7B | 0.06 (0.13) | 0.59 (0.06) | 0.18 (0.04) | 0.17 (0.05) | 0.46 (0.06) | 7.0 |
| **Qwen3-1.7B + SFT** | 0.15 (0.13) | 0.63 (0.06) | 0.21 (0.05) | 0.16 (0.05) | 0.49 (0.06) | 7.3 |
| Qwen3-4B | 0.21 (0.13) | 0.58 (0.06) | 0.23 (0.05) | 0.18 (0.05) | 0.49 (0.06) | 4.5 |
| gpt-oss-20b (different setup, see below) | -0.03 (0.15) | 0.60 (0.06) | 0.27 (0.06) | 0.12 (0.04) | 0.37 (0.06) | 8.0 |

## Reading it
- **No agent beats the always-urgent floor (0.52) on reward.** The best, Qwen3-4B untrained, is at 0.21. Over-triage costs
  little in v2 and under-triage costs a lot, so never asking and saying "urgent" is hard to beat on this set.
- SFT helps the small models: the 0.6B goes from -0.95 to 0.05 (correct 0.27 to 0.63, almost no failures to
  decide), the 1.7B from 0.06 to 0.15. The 1.7B gain is within one standard error, so treat it as unproven.
  Standard errors are about 0.13 with 60 cases, so most gaps between rows are not significant.
- The SFT agents ask more questions (7 to 8) than the untrained 4B (4.5) but their undertriage is still 0.2.
- The teacher (Qwen3-30B-A3B) is the ceiling for this data: it scored mean reward 0.77 on the synthetic train cases, not on
  held-out, and has not been run on held-out yet.

## Setup details and caveats
- gpt-oss-20b ran via NVIDIA's free API with the `zero_shot` prompt, text protocol, 1 epoch and a Nemotron simulator and
  matcher, so it is **not comparable** to the other rows (different prompt, protocol, simulator, epochs).
- SFT: LoRA r=16 on all linear layers, lr 1e-4, 3 epochs (180 steps), batch 16, on 129 teacher episodes from 126 cases
  (about 940 assistant-turn examples), loss on assistant turns only, Modal L4. Config in `configs/sft-qwen3-*.yaml`;
  checkpoints and TensorBoard logs in `NTaylor/triage-gym-checkpoints` under `runs/sft-qwen3-*`. One seed, no tuning.
- The training data is unvalidated synthetic data from one teacher model that also played patient and matcher. Evaluation
  uses that same model as simulator and matcher, which may favour agents trained on its transcripts.
- Bug found and fixed on the way: the earlier `data/sft-modal.*` files contained no assistant turns (tool calls were
  dropped when reading the logs), so training on them would have taught nothing. Data was regenerated and rebuilt.

## Cost
Estimate from uptime, not read from Modal's billing page: the 30B server (about 1 h, L40S), three L4 agent servers
(under 1 h each, scale-to-zero), two L4 training jobs (about 40 and 25 min). Roughly $4 to $5 for this run, on top of
about $3 earlier in the month. Please check modal.com/settings/usage. All Modal apps were stopped afterwards.
