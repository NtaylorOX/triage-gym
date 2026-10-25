# Experiment log

One short entry per experiment, newest last. Each says what we tried, what happened, what it tells us, and what we do next.
Numbers come from `results/` files; the Inspect logs themselves are git-ignored, so some details can no longer be re-read.
Add new entries at the bottom with the next number. Keep them short and say plainly what was run and what was only written.

**Models used so far** (all original April-2025 Qwen3 releases; Qwen3.5, 3.6 and 3.8 have since been released): students `Qwen/Qwen3-0.6B`, `Qwen/Qwen3-1.7B`,
`Qwen/Qwen3-4B` (the post-trained hybrid-thinking models, not `-Base`); teacher, simulated patient and matcher
`Qwen/Qwen3-30B-A3B-FP8`. Thinking is switched off through the chat template (`enable_thinking=false`).

**Reward and test sets at a glance.** Reward v1 never punished over-triage; v2 did mildly; v3 (current) charges over-triage half the matching
under-triage penalty. Test set = the 60 sealed Mount Sinai vignettes (`cases/heldout`, 28 emergency / 14 urgent / 10 routine / 8 self-care),
plus, from entry 8, 40 low-acuity controls in `cases/heldout-controls`. Nothing in either is ever used for training or tuning.

---

## 1. Prompted baseline, gpt-oss-20b (2026-10-23)
- **Tried:** zero-shot gpt-oss-20b on 20 dev cases through NVIDIA's free API.
- **Result:** reward -0.51; it undertriaged 9 of 20. Below the always-emergency floor (0.36). n=20, one run.
- **Tells us:** a general chat model asked to triage is not safe by default, and the dev set is too small to say more.
- **Next:** build the floors and a bigger set (entries 2 and 3).

## 2. Floor baselines (2026-10-23)
- **Tried:** scripted agents that never ask and always give one level, on dev.
- **Result:** under reward v1/v2 "always emergency" scored best (0.36). A constant beating the model means the reward was exploitable.
- **Tells us:** a reward has to be checked against constants before anything is trained on it.
- **Next:** reward v2, then repeat on the real held-out set.

## 3. Held-out set and teacher data (2026-10-24)
- **Tried:** converted 60 Mount Sinai vignettes into the sealed held-out set; generated synthetic train cases (49, then 157, then 373,
  unreviewed) and teacher episodes with Qwen3-30B-A3B on Modal.
- **Result:** teacher scored 0.77 on the synthetic train cases (v2 reward). Red flags on held-out were tagged by Claude, not a clinician.
- **Tells us:** the pipeline runs end to end. Synthetic train cases are easier than the vignettes, which we see later (entry 6).
- **Next:** train a student (entry 4).

## 4. SFT round 1 (2026-10-24)
- **Tried:** LoRA SFT on 129 teacher episodes (126 cases) for Qwen3-0.6B and 1.7B. First fixed a bug where the SFT files had no assistant turns.
- **Result (v2, 60 held-out):** 0.6B went -0.95 to 0.05; 1.7B 0.06 to 0.15 (within noise). Always-urgent still scored 0.52.
- **Tells us:** SFT mostly fixed the 0.6B's format failures. It did not teach better triage.
- **Next:** fix the reward, then try more data.

## 5. Reward v3 (2026-10-24)
- **Tried:** over-triage now costs half the matching under-triage penalty; constants set from train and dev gold, not held-out.
- **Result:** always-urgent 0.52 to 0.28; always-emergency 0.43 to 0.05.
- **Tells us:** the reward is less exploitable but the floor is still positive because held-out is mostly urgent or emergency (entry 7).
- **Next:** more data (entry 6).

## 6. SFT round 2, more teacher data (2026-10-24)
- **Tried:** 373 train cases, three patient personas, best 2 correct episodes per case; trained 1.7B and 4B.
- **Result (v3):** worse than their bases: 1.7B -0.09 to -0.30, 4B 0.03 to -0.12. Untrained teacher scores -0.16 on held-out, and 18% of its
  episodes end with no decision (-2 each). One seed each; the 1.7B run was cut at its timeout.
- **Tells us:** a teacher that fails this often caps the student. Directional, not a clean ablation.
- **Next:** find out why the teacher fails to decide before spending more (entry 9).

## 7. Held-out label mix check (2026-10-25)
- **Tried:** counted gold labels in the 60 held-out cases and what each constant scores.
- **Result:** 28 emergency, 14 urgent, 10 routine, 8 self-care. "Urgent" is an acceptable answer on 38 of 60 cases (63%).
- **Tells us:** the set tests whether a model spots danger, but it cannot show the model stays calm on mild cases, so a cautious constant looks good.
- **Next:** add controls and a balanced metric (entry 8).

## 8. Low-acuity controls and a balanced metric (2026-10-25)
- **Tried:** wrote 40 synthetic low-acuity cases (19 self-care, 21 routine; none with red flags) in `cases/heldout-controls`, kept apart from
  the original 60 and refused by `sft_data.py` like held-out. Added `balanced_reward` (mean of per-gold-class mean rewards).
  The cases were written by Claude and are not clinician-reviewed; this is the weakest part of the set.
- **Result (floors only, offline, `results/heldout-balance.md`):** on the controls always-urgent scores -0.74 and always-self_care 0.30;
  on the combined 100 cases always-urgent is -0.12 (balanced 0.02) and every constant is negative. Models have **not** yet been run on the controls.
- **Tells us:** a constant can no longer look good on the combined set. We still need to see where the models land.
- **Next:** run the existing models on the controls (needs a small Modal spend, awaiting Niall's go-ahead). Report the original 60, the controls, and the combined set separately.

## 9. Why does the teacher end without a decision? (2026-10-25, not resolved)
- **Tried:** read the code paths without GPU. The old Inspect logs are gone (git-ignored), so the failed transcripts cannot be read.
- **Result:** the code cannot say which cause it is. An episode has no decision if it runs out of 12 turns, or if replies are not valid
  actions. In the tool protocol a reply with no tool call, or a `dispose` the tool rejects, still burns a turn. The `checklist` prompt pushes the
  agent to keep asking, and held-out vignettes carry long lab lists inside an 8192-token context. Not yet checked: malformed tool-call
  JSON from the hermes parser, whether the original (non-2507) Qwen3-30B-A3B in non-thinking mode handles tools worse, and whether any episodes hit the context limit.
- **Tells us:** the cause is unknown, so "get a stronger teacher" is a guess. Added `end_reason` and `n_invalid` to every episode record so the next run shows it directly.
- **Next:** one cheap teacher run on the 60 held-out (evaluation only) with transcripts saved. Needs Niall's go-ahead for roughly 1 GPU-hour. Then decide between prompt/parser fixes, `Qwen3-30B-A3B-Instruct-2507`, or keeping only episodes that end in a correct decision.

## 10. Hand-authored pilot episodes with a quality gate (2026-10-25)
- **Tried:** 20 episodes on 20 train cases (5 per level, never held-out), written by Claude as both agent and patient, in `data/pilot/episodes.yaml`.
  Patient replies are the unlocked facts' own text. `episode_gate.py` checks: a decision exists, label is acceptable, every red flag was
  asked about, at most 11 questions, no repeated questions, no facts outside the case. Rows are in `data/sft-pilot.jsonl` (same tool format as the other SFT files).
- **Result:** all 20 pass the gate: mean 4.5 questions, mean reward 1.11. For reference the kept 30B teacher episodes (`data/sft-v3.train.jsonl`, already
  filtered) average 6.3 questions and reward 1.10. This is **not a like-for-like comparison**: the 30B rows were selected after the fact, while the
  authored ones were written knowing each case's facts, which makes the questions better targeted than a real agent could manage. Two replies
  (low-mood and hangover cases) are safety questions the case has no fact for, so they carry text we wrote; both are flagged `reply_extra`.
- **Case data findings while reading 20 cases:** two gold labels look too low (bright red blood in vomit and severe asthma are marked urgent; emergency is
  also acceptable, so those episodes pass). Several "red flags" are weak, e.g. "I had a cold last week" and "I'm worried it might be an infection".
  Some `unlocked_by` hints do not match the fact they unlock. That is a data-quality blocker for any teacher, not just a weak one.
- **Tells us:** a gate is cheap and works, and authored data can meet it. It does not yet show the data teaches a student better triage.
- **Next:** audit and fix the train cases' labels and red flags; train a small student on pilot plus gated teacher data and test on held-out and controls (needs a GPU go-ahead).

## 11. Keep and browse every generated text (2026-10-25)
- **Tried:** added `tracing.py` and `docs/tracing.md`: Inspect logs pushed to a private HF dataset, an end-reason diagnosis (`out_of_turns`,
  `invalid_format`, `invalid_then_asking`, `error`), and an importer that turns each Inspect log into an MLflow run with one trace per
  episode (a span per agent, patient and matcher call). TensorBoard stays for training curves; MLflow is optional in `train.py`.
- **Result:** offline only. Tests pass, and three scripted episodes (decided, out of turns, invalid replies) showed up correctly in a local MLflow 3.17 UI
  and in `diagnose`. Hub push/pull and the `train.py` switch are written but not run; no real model episodes were traced.
- **Tells us:** from now on no run should happen without its logs being pushed, so entry 9's question can be answered from transcripts.
- **Next:** push logs from the teacher diagnostic run (entry 9), then use `diagnose` on them.
