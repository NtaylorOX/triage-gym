# Why did Qwen3-8B GRPO not beat the base model? Diagnosis from the saved run (2026-12-01)

Run `20261201-072821` (Qwen3-8B, LoRA GRPO, no SFT, 100 steps x 4 cases x 8 samples, thinking off; PR #38).
Everything below is offline analysis of files the run already saved on the Hub
(`NTaylor/triage-gym-checkpoints/modal-runs/20261201-072821/`: trainer state, 80 logged training rollouts, 60+60 dev
transcripts). No Modal credit was spent and nothing was trained. Reproduce with
`python scripts/analyse_run.py <run folder>`. Statements marked *(inferred)* are my reading, not tested.

## Short answer

1. **There is probably no real "got worse" to explain.** Dev reward 0.252 to 0.027 is a paired difference of -0.23 with a
   95% interval of [-0.65, +0.17] once whole conditions are resampled (the 60 dev cases are 16 conditions with 1 to 5
   near-copies each, so the effective n is about 16, not 60). Six conditions carry the drop; one (head injury) goes the other way.
2. **The "rise to step 80 then collapse" is noise plus a learning-rate schedule.** Per-step reward SD is 0.46, so a 20-step
   mean has SE 0.10: steps 61-80 average 0.21, steps 81-100 average 0.00 (about 1.5 SE apart). The learning rate decays
   linearly to 0, so only 4% of the total learning rate was spent in the last 20 steps (2.1e-6 at step 80). Instability is not
   plausible: entropy is flat (0.17 to 0.18), grad norm falls (0.10 to 0.08), no clipping at all.
3. **But the training signal is mostly noise, and it points at the wrong thing.** See cause A.

## Ranked causes, with evidence and the cheapest test

**A. Group-normalised advantages turn the 0.03-per-question cost into the whole learning signal (most likely, partly real effect).**
TRL's default `scale_rewards="group"` divides by the group's reward SD (confirmed in the saved `training_args.bin`:
`scale_rewards=group`, `loss_type=dapo`, temperature 1.0, beta 0). In 12 of 20 logged groups all four logged samples chose
the *same* triage level, and the policy is near-deterministic (entropy 0.17). In 9 of those 12 the only reward difference is the
question cost, e.g. rewards `[-1.68, -1.68, -1.68, -1.65]` get advantages `[-0.5, -0.5, -0.5, +1.5]`: the sample that
asked one question fewer is rewarded as strongly as a correct decision would be. `frac_reward_zero_std` (5 to 20%) hides this
because it only counts exact ties. Consistent with this, dev questions fell 3.95 to 3.13 (about 5 SE), red-flag recall 0.86
to 0.79, and emergencies called urgent rose 6 to 10 of 15 *(inferred causal link; the logged groups are 4 of 8 samples and one case per logged step)*.
Cheapest test: re-run 100 steps with `scale_rewards="none"` (or a std floor of about 0.3, or no question cost) and compare
the dev question count first. About $5, one seed. Offline pre-check, free: recompute advantages for the other 60 logged rollouts under both rules.

**B. The patient simulator and matcher are Qwen3-1.7B, so rewards are noisy and sometimes wrong.**
Earlier runs used a 30B simulator; DoctorAgent-RL uses a 7B. In dev transcripts the patient contradicts the case:
`v5-hypoglycaemia-insulin-07` volunteers "I skipped lunch after the injection", then answers "I have been eating normally";
the CO case answers "I haven't experienced headaches" and then "I feel dizzy" in the same reply. If the same question gets
different truths, the model cannot learn which questions pay. Not measured yet: how often this happens, and how often the matcher
fails to unlock a fact. Cheapest test (free, no training): ask 20 fixed questions on 20 cases 5 times each with the 1.7B and
with a bigger model (NVIDIA free tier or the 5080) and measure self-consistency and fact-unlock agreement.

**C. Train and dev differ in protocol and in conditions, so training reward is not the dev metric.**
Same reward function (`TriageEpisode.score()`; checked), thinking off in both, no forced tool_choice. But: training draws a
question budget of 4 to 10 per row and appends "[Questions left: n]" to every patient reply, at temperature 1.0; dev uses a
fixed budget of 11, no reminder, temperature 0.7. The base model behaves differently under the two: about 5.4 asks per
training episode (6.4 tool calls including the decision) against 3.95 on dev. Dev also uses 16 conditions the model never trains on
(the split is by condition), while training saw at most about 5 rows per condition. Base mean reward is -0.35 over the first 10
training steps but +0.25 on dev, so the two sets are not on the same scale. Cheapest test: score base on 60 train cases with the dev
protocol and on the dev cases with the training protocol (about $1 on Modal, or free on the 5080).

**D. Too little optimisation and too little diversity to learn anything real.**
LoRA r=16, lr 1e-5 decaying to 0, 100 steps of 4 cases (400 rows, 82 conditions), no KL, clip ratio 0 at every step, entropy never moved.
DoctorAgent-RL's RL lr is 1e-6 but I could not confirm whether that is full fine-tuning; 1e-5 is a normal LoRA value, so this is not
obviously wrong, just small. Cheapest test: none needed before A and B; if A is fixed and nothing moves, try 3x lr and 8 cases per step.

**E. Evaluation is too noisy to see a real effect.** One episode per case at temperature 0.7, 60 cases, 16 conditions.
Combined SE on the dev gap about 0.18 (naive) and wider by condition. DoctorAgent-RL's RL ablation is about 6.5% relative, which
would be far below this noise. Cheapest test: score all 160 dev cases with 3 samples each, for base and for checkpoints 40, 80 and 100
(about $2 to $3 of H100 if run together; ask before spending).

**Ruled out from the logs:** truncation (clipped ratio 0, mean completion 325 to 355 tokens), tool-call failures (failure frequency 0),
format errors, training instability (above), vLLM/trainer mismatch as a main driver (mean logp difference 0.011 to 0.015, though the
minimum importance ratio drops to 1e-4 in late steps: some tokens are badly mismatched, worth a look *(inferred minor)*).

## Gap analysis against DoctorAgent-RL (facts from `docs/replication-candidates.md`, PR #21; their items stay unverified)

| | DoctorAgent-RL | Ours (this run) | Likely to matter? |
|---|---|---|---|
| Warm start | SFT on 1,000 dialogues with short DeepSeek-V3 reasoning, then RL; removing SFT costs 5.5% | None (earlier SFT attempts on template data hurt, entries 18 to 23) | **Yes.** Format and question style are learned before RL, so RL starts from a policy that already asks informative questions |
| Data | 8,086 train dialogues from real consultation corpora | 82 hand-written conditions expanded to 1,148 near-copies; dev is 16 other conditions | **Yes.** About 5 distinct conditions per 4 steps; transfer to new conditions is a hard test |
| Reward | Small diagnosis/recommendation reward, format penalty -2, no decision by the budget -5 | 4-level ordinal disposition + 0.5 x red-flag recall - 0.03 per question | **Yes** (cause A): our question cost is the only difference between most samples |
| Simulated patient | Qwen2.5-7B | Qwen3-1.7B | **Yes** (cause B) |
| Doctor model | Qwen2.5-7B-Instruct | Qwen3-8B | No |
| Rollout format | Plain text, `<think>` + `<answer>` tags | `ask` / `dispose` tools, thinking off | Unknown; no one has compared (our docs) |
| Turn budget | Random 2 to 10, "Turn n/max" | Random 4 to 10 with reminder (train) vs 11 and none (eval) | Mismatch is ours (cause C) |
| Optimiser | GRPO, group 8, lr 1e-6, KL 0.001 | GRPO, group 8, LoRA lr 1e-5 to 0, KL 0, 100 steps | Possibly |
| Evaluation | 2,082 test samples, LLM-judge similarity | 60 cases, 16 conditions, one sample each | **Yes** (cause E): they can see 6.5%, we cannot |

Most likely explanation of the gap: we are missing the SFT warm start and real-ish data, we use a much weaker patient, and our reward and
advantage scaling make question count the dominant signal. Not tested: that any one of these closes the gap.

## Problems log (symptom, diagnosis, fix)

| # | Symptom | Diagnosis | Fix / status |
|---|---|---|---|
| 1 | Tuned dev reward 0.03 vs base 0.25 | Within noise: paired -0.23, condition-level 95% CI [-0.65, +0.17]; 16 independent conditions | Report with condition-level intervals; score all 160 dev cases, several samples (`scripts/analyse_run.py`). Not yet re-run |
| 2 | Reward "collapses" after step 80 | Noise (20-step SE 0.10) and lr decayed to 2e-6; no instability signs | None needed; do not read block means of 10 steps |
| 3 | Fewer questions, more emergencies called urgent | Likely std-normalised advantages amplifying the 0.03 question cost in groups with identical decisions | Test `scale_rewards="none"`. Not yet run |
| 4 | Patient contradicts the case | 1.7B simulator and matcher | Measure consistency; use a 7B+ simulator (needs a second GPU or an API) |
| 5 | Dev and train protocol differ | Budget 11 and no reminder vs 4 to 10 with reminder; temp 0.7 vs 1.0 | Make the eval use the training protocol, or train with the eval protocol |
| 6 | `frac_reward_zero_std` looked healthy (5 to 20%) | It counts only exact ties; near-ties still get unit-size advantages | Log "std below 0.1" instead |
| 7 | Best block checkpoint not kept | `save_total_limit=2` and no dev eval during training | Keep every 20th checkpoint and score them afterwards (they are all on the Hub here) |

## Writeup outline

**If an improvement is found (A or B fixed):** 1. Task and environment; 2. Reward design; 3. Baselines (always-urgent, prompted base);
4. First GRPO attempt and why it did not work (this document, as the "negative result" section); 5. Fixes, one at a time, with
condition-level intervals; 6. Results vs the DoctorAgent-RL shape (SFT-only vs SFT+RL); 7. Limits (synthetic cases, LLM-written labels, small dev).

**If nothing improves (honest case study):** 1. Goal and why triage by question-asking is interesting; 2. Environment and reward;
3. What a first RL attempt looks like when the metric is noisy: eval power, clustered cases (16 effective), noise of a 1.7B patient;
4. Seven problems and how each was diagnosed (the table above) with the figures from `scripts/analyse_run.py`;
5. What the published recipe has that we did not (gap table); 6. What would need to be true for this to work (real dialogues, bigger
simulator, warm start, hundreds of dev cases); 7. Not medical advice, synthetic data only.
Either way, every number needs a log or results file behind it; cite this run id.
