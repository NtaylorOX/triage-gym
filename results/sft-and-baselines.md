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

---

# Update 2026-10-24 (later): reward v3, better data, second SFT round

Niall asked to fix the reward and the data. Everything below is on the same 60 held-out cases (2 epochs each), rescored
with reward v3 (`python -m triage_gym.summarise --rescore`, no model calls). Standard errors here are per episode, so
they are smaller than in the table above (which clustered by case); treat gaps under about 0.2 as noise.

**Reward v3:** over-triage costs half the matching under-triage penalty (one level over -0.5, two or more -1.0).
Under v2 "always urgent" scored 0.52 on held-out. Under v3 it scores **0.28**, always-emergency 0.05
(`results/floor-baselines-heldout.md`; dev: -0.32 and -0.07). The constants were set from the train and dev gold
distributions, not tuned on held-out. Held-out gold is skewed towards urgent, which is why that floor stays positive.

**Data v3:** 373 synthetic train cases (was 157), teacher = Qwen3-30B-A3B on Modal with plain (2 epochs), minimiser
(2) and anxious (1) patients, best 2 correct episodes per case with full red-flag recall: 312 train / 99 val episodes
(`data/sft-v3.*`). Teacher mean reward on the train cases as logged (v2 scoring): plain 0.62, minimiser 0.78, anxious 0.48; not validated by a clinician.

| agent (held-out, reward v3) | reward | correct | undertriage | overtriage | red-flag recall | questions |
|---|---|---|---|---|---|---|
| always urgent (floor) | 0.28 | 0.63 | 0.07 | 0.30 | n/a | 0 |
| Qwen3-0.6B | -1.04 | 0.27 | 0.56 | 0.09 | 0.38 | 4.5 |
| Qwen3-0.6B + SFT (round 1) | -0.03 | 0.63 | 0.23 | 0.12 | 0.47 | 7.6 |
| Qwen3-1.7B | -0.09 | 0.59 | 0.18 | 0.17 | 0.46 | 7.0 |
| Qwen3-1.7B + SFT (round 1) | 0.04 | 0.63 | 0.21 | 0.16 | 0.49 | 7.3 |
| Qwen3-1.7B + SFT (v3 data) | -0.30 | 0.54 | 0.36 | 0.10 | 0.44 | 6.6 |
| Qwen3-4B | 0.03 | 0.58 | 0.23 | 0.18 | 0.49 | 4.5 |
| Qwen3-4B + SFT (v3 data) | -0.12 | 0.57 | 0.28 | 0.14 | 0.48 | 7.6 |
| teacher Qwen3-30B-A3B (no training) | -0.16 | 0.58 | 0.09 | 0.14 | 0.46 | 6.0 |
| gpt-oss-20b (different setup, not comparable) | -0.15 | 0.60 | 0.27 | 0.12 | 0.37 | 8.0 |

## Reading it
- **The bigger data did not help; the v3 SFT agents are worse than their untrained bases** (1.7B: -0.09 to -0.30;
  4B: 0.03 to -0.12), and worse than round 1. With one seed each and a 1.7B run cut at its timeout (checkpoint 350 of 429,
  about 2.4 epochs) this is not a clean ablation, but the direction is consistent: more teacher data raised undertriage.
- **The teacher is not a good enough teacher on this set.** Untrained Qwen3-30B-A3B scores -0.16 on held-out (18% of its
  episodes end without a disposition, which costs -2 each), so distilling it caps the student near that level. The 0.6B
  jump in round 1 came from fixing the base model's format failures, not from better triage.
- **Every agent is below the always-urgent floor (0.28) under v3 too.** The gap is now smaller (v2: 0.52 vs 0.21), but no
  model gets more cases right than the constant "urgent" (0.63) and all of them undertriage 3 to 8 times as often.
- Possible causes (not tested): the synthetic cases are shorter and cleaner than the vignettes; the teacher/simulator/
  matcher are one model, so teacher episodes are partly self-consistent rather than correct; the best-of-2 filter keeps
  episodes that are correct but not safe-leaning. Next options: a teacher that is actually good on this set (a larger
  model), rejection sampling against a clinician-checked set, or RL on the reward with an explicit undertriage penalty.

## Cost (estimates from uptime, not Modal's billing page)
Round 2: 30B server about 2.5 h (L40S), two training jobs (4B on L40S about 45 min, 1.7B on L4 75 min), agent servers
under 1 h in total. Roughly $7 to $8. With round 1 and the earlier $3, about $15 of the $30 monthly credit by the local
estimate; please check modal.com/settings/usage. All Modal apps are stopped.
