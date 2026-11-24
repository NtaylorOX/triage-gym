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

**Data paths.** Entries below name datasets as they were at the time (`cases/train-v5`, `data/sft-claude-v5.jsonl`, ...). Since 2026-11-24 the current sets use plain names (`cases/train`, `cases/dev`, `data/sft-think.jsonl`) and everything older is archived on the Hub at `NTaylor/triage-gym-data`, revision `v2-2026-11-24`. See `data/CATALOG.md`.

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

## 9. Why does the teacher end without a decision? (2026-10-25, answered)
- **Tried:** re-ran Qwen3-30B-A3B-FP8 as agent, patient and matcher on the 60 held-out cases, one epoch, tool protocol, `checklist` prompt, on Modal (evaluation only,
  two short runs, about $0.5 of L40S by my estimate, apps stopped). The old logs were lost, so this also recreated the transcripts. Episodes now record `end_reason` and `n_invalid`.
- **Result:** 9 of 60 episodes (15%) ended with no decision. In **8 of the 9** the model never called a tool: it wrote its question as plain text, the environment answered
  "please use the `ask` tool", and the model repeated the same question until the 12 turns ran out (0 questions asked, 12 invalid replies; the ninth alternated, 6 questions and 6 plain-text replies; sample in `results/teacher-diagnostic.md`).
  Across all 60 episodes there were 2.1 wasted turns each. Not the cause: thinking mode, context length (no errors), or the turn limit.
  Re-running with `tool_choice` forced to "any" (`-T force_tool=true`): 0 of 60 without a decision.
- **Numbers (reward v3, rescored, one run each, SE about 0.12):**

| teacher run | reward | correct | undertriage | overtriage | no decision | balanced reward |
|---|---|---|---|---|---|---|
| as before (free tool choice) | 0.01 | 0.67 | 0.10 | 0.08 | 0.15 | -0.26 |
| tool call forced | 0.13 | 0.67 | 0.18 | 0.15 | 0.00 | -0.04 |
| always urgent (floor) | 0.28 | 0.63 | 0.07 | 0.30 | 0.00 | 0.02 |

- **Tells us:** the main blocker for the teacher was the tool protocol, not weak medicine. Forcing a tool call removes the failures, but the freed-up episodes under-triage, so the
  teacher still does not beat the constant "urgent" on the 60. It is a usable generator for the gated pipeline, not a good judge. The earlier "-0.16" teacher figure was inflated by these -2 penalties.
  The same issue explains why SFT on tool-call data fixed the 0.6B model's format failures in entry 4.
- **Next:** use forced tool choice for all teacher and eval runs; keep every episode through the gate (entries 10 to 12); try a newer teacher later if the data still looks weak.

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

## 11. Under-triage was counted as correct in the training data (2026-10-25)
- **Tried:** audited all 373 synthetic train cases and checked the `acceptable` lists against the SFT-v3 episodes (`data/pilot/case-audit.yaml`).
- **Result:** 120 of 126 emergency cases list "urgent" as acceptable, and 76 of 94 urgent cases list "routine". That is 196 of 220 emergency and urgent cases
  (89%) where saying a less urgent level counts as correct and scores +1. In the kept SFT-v3 episodes the final level was less urgent than gold in 48 of 312
  train rows (15%) and 34 of 99 val rows (34%). The data was teaching under-triage. Reading 108 cases also showed weak red flags, hints that do not match their fact,
  wrong-person facts, a toddler with age 18, and only 30 distinct complaints across the 373 cases.
- **Tells us:** this likely explains why more teacher data raised under-triage in entry 6 (0.21 to 0.36 for the 1.7B). The held-out set is not affected, since its
  edge cases take the more urgent level as gold.
- **Fixed:** `episode_gate.py` and `sft_data.is_good` now reject any episode whose level is less urgent than gold. **Not fixed:** the `acceptable` lists themselves, so train-case rewards still allow under-triage.
- **Next:** rebuild the SFT set with the stricter rule; tighten the lists.

## 12. Authored episodes and the choice of a newer student (2026-10-25)
- **Tried:** extended the pilot to 108 gated episodes on 108 train cases (`data/pilot/episodes*.yaml`, `data/sft-claude.jsonl`; 3 replies contain text
  that is not a case fact, flagged). Looked up newer small models on the Hugging Face API.
- **Result:** all 108 pass the gate: mean 4.8 questions, mean reward 1.14. The gate is checkable but the fact-to-question mapping is the author's claim.
  Student candidates: Qwen3.5-0.8B, 2B and 4B (Apache-2.0, released Feb 2026). They are multimodal and hybrid: 3 linear-attention layers to every full-attention layer.
  Qwen publishes residual-stream SAEs for **Qwen3.5-2B-Base** (and 9B-Base), not for 0.8B or 4B. The 2B tokenizer and chat template accept our tool-call rows
  with thinking switched off (checked with transformers 5.20.2, no model loaded). The template writes tool calls as XML, so the vLLM server needs a parser for that
  format (`qwen3_coder` is my expectation, unverified), not `hermes`.
- **Decision:** use **Qwen3.5-2B** as the main student, and Qwen3.5-4B as the bigger comparison. The SAEs are for the Base model, so how well they transfer to our fine-tune is a question to test.
- **Not verified:** that TRL, PEFT and vLLM train and serve Qwen3.5 correctly on our setup, and training speed without the linear-attention kernels. That needs a tiny GPU smoke run.
- **Next:** smoke-train the 2B on the gated data (needs a GPU go-ahead); then author episodes on new complaints for variety.

## 13. Keep and browse every generated text (2026-10-25)
- **Tried:** added `tracing.py` and `docs/tracing.md`: Inspect logs pushed to a private HF dataset, an end-reason diagnosis (`out_of_turns`,
  `invalid_format`, `invalid_then_asking`, `error`), and an importer that turns each Inspect log into an MLflow run with one trace per
  episode (a span per agent, patient and matcher call). TensorBoard stays for training curves; MLflow is optional in `train.py`.
- **Result:** offline only. Tests pass, and three scripted episodes (decided, out of turns, invalid replies) showed up correctly in a local MLflow 3.17 UI
  and in `diagnose`. Hub push/pull and the `train.py` switch are written but not run; no real model episodes were traced.
- **Tells us:** from now on no run should happen without its logs being pushed, so questions like entry 9's can be answered from transcripts.
- **Next:** push logs of future runs and use `diagnose` on them. The entry 9 logs were analysed locally and not pushed.

## 14. Newest models, and 73 episodes on new complaints (2026-10-25)
- **Tried:** checked the Hugging Face API for the latest open models, and authored 73 new complaints (`data/pilot/bundles/`, built by `author_bundle.py` into
  `cases/train-v2/` and `data/pilot/episodes-v2.yaml`). The mix covers emergency, urgent, routine and self-care, none overlapping the 30 original train complaints or the controls.
- **Result:** newest models: Qwen3.8-27B (Apache-2.0) is the only latest-generation teacher that fits one L40S; no Qwen newer than 3.5 comes in a small size; DeepSeek V4.1-Flash (763B)
  and V4-Pro (1.6T) are far too large for one GPU. All 73 episodes pass the gate: mean 4.3 questions, mean reward 1.15, no reply text outside the case.
- **Tells us:** the bundles are written by Claude knowing the facts, so the questions are better targeted than a real agent's will be. They teach format and coverage, not search.
  The new cases are train-only; nothing here touches the held-out sets.
- **Not verified:** Qwen3.8-27B as teacher (never run). Licences are from the model cards (unverified).
- **Next:** the Qwen3.5-2B smoke train result (entry 15), then train on the combined gated set.

## 15. Qwen3.5-2B smoke train (2026-10-25)
- **Tried:** 30 LoRA SFT steps (r16) of `Qwen/Qwen3.5-2B` on the 108 gated episodes (622 assistant-turn examples) on a Modal L4, about 13 minutes. The first attempt failed because TRL tried to
  load a processor that needs torchvision; passing `processing_class=tokenizer` fixed it.
- **Result:** it trains. Loss fell from 1.00 (step 2) to about 0.4 to 0.5 by step 10 and stayed there, token accuracy 0.78 to about 0.88. The checkpoint is on the Hub at `runs/sft-claude-qwen35-2b-smoke/checkpoint-30`.
  Cost was roughly $0.25 by my estimate (L4 hourly rate not checked; recorded in the local ledger).
- **Tells us:** TRL, PEFT and the Qwen3.5 chat template work together on our rows. It says nothing about triage quality; that needs held-out and control runs.
- **Not verified:** vLLM serving of this model (the tool-call parser), and any held-out score.
- **Next:** serve the checkpoint and score it on the held-out set and controls, then train on the larger gated set (108 + 73 episodes).

## 16. Traces repo was empty: fixed (2026-10-25)
- **Found:** `NTaylor/triage-gym-traces` returned 404. Entry 13 wrote the push code but nothing ever called it; pushing was a manual command nobody ran.
- **Fixed:** `tracing run <run-id> -- <inspect eval args>` now runs the eval, uploads the logs every 60 s and once more at the end even if the eval fails. `mlflow` now finds `.eval` files in nested folders (it silently imported nothing when pointed at a pulled parent folder).
- **Result:** the repo now exists (private) with the two teacher-diagnostic logs from today. Checked for real: push, pull, and MLflow import of the pulled log, plus a mock-model eval through `tracing run`. Not checked: a run on Modal.
- **Next:** use `tracing run` for every eval, including the held-out scoring.

## 17. Qwen3.5-2B: SFT on 181 authored episodes, scored (2026-10-25)
- **Tried:** trained Qwen3.5-2B (LoRA r16, 189 steps, loss 0.8 to about 0.25, checkpoint per epoch) on the 181 gated episodes; served base, smoke and full adapters with vLLM (parser `qwen3_coder`, works with LoRA);
  scored all three on the 60 held-out cases and the 40 controls, one episode per case. Traces are in the Hub dataset (`q35-<agent>-<set>`). Cost about $2 by the local ledger (estimate).
- **Result:** (full tables in `results/qwen35-2b-sft.md`) held-out reward: base 0.03, smoke -0.57, full -0.57, always-urgent 0.28. Full model under-triages 52% of held-out cases and red-flag recall stays 0.44.
  Controls: base 0.20 correct (over-triages 78%), full 0.93 correct, reward 0.73.
- **Tells us:** SFT moved the model from over-triage to under-triage on the independent held-out set. It asks fewer questions (4.6 vs 9.0) and not the red-flag ones. The control gain is likely inflated, since controls and training episodes share an author.
  Still below the always-urgent floor on held-out, so this is not yet a useful agent. SEs are 0.13 to 0.17, one run per case.
- **Not verified:** whether the cause is too few questions in the data (mean 4.6), the authored questions being too targeted to ask what an unseen vignette needs, or too few emergency examples. Not checked.
- **Next:** look at the held-out episodes the full model under-triages (traces) to find the cause before more training; check the emergency share of the training set.

## 18. Why the fine-tuned 2B under-triages held-out (audit, 2026-10-25)
- **Checked:** class mix, opening style, template and masking, eval format, overfitting, and the wrong held-out episodes (logs `q35-v2-heldout`).
- **Found:** class mix is not the cause (training 31% emergency / 26% urgent / 22% routine / 21% self-care; held-out 47 / 23 / 17 / 13). Format matches: same checklist system prompt and tool schema, thinking off in both, loss only on assistant turns
  (prompt/completion pairs). Not overfitting: the 30-step smoke model already under-triages (0.45) as much as the 189-step one (0.52).
  The cause is the openings. All 56 training emergencies open with an alarming, explicit complaint ("can't breathe", "crushing chest pain") and none of their 371 red-flag facts is volunteered. The held-out emergencies open mild or minimised
  ("mostly fine, mild muscle cramps", "one black tarry stool", "arm numb for 15 minutes, resolved") and only a targeted question reveals the danger. The model learned the opening's tone as the label and then stops after about 5 generic questions.
  Of 28 held-out emergencies the trained model gets 2 right and calls 17 routine or self-care; the base model, which asks about 9 questions, gets 8 right.
- **Tells us:** this is a data design problem, not a training bug. The authored questions are chosen knowing the hidden fact, so the model never has to discover one.
- **Not verified:** that adding concealed-emergency training cases fixes it.
- **Next:** author emergency/urgent cases whose opening sounds mild, with the red flag only revealed by a specific question (and matching low-acuity cases with an alarming-sounding but benign opening); write the questions as generic screening, not fact-targeted; then retrain and re-score.

## 19. The matcher was too strict, so held-out scores were understated (2026-10-25)
- **Found:** in the `sinai-e16` trace, "Do you take any medicines?" unlocked nothing although the case keys a red flag to exactly that. Probing the matcher with canonical questions for each fact topic, with all facts available as in a real episode,
  unlocked 19% (symptoms in more detail), 96% (tests), 51% (medicines) and 86% (examination) of the facts allowed by the 2-fact answer cap.
- **Fixed:** loosened the matcher prompt (topic-level match, with an example). Probe recall is now 99 to 100% in all four topics; 19 of 240 irrelevant questions (8%) unlock something, not inspected (I suspect "Do you smoke or drink?" opening the history fact). Not checked: a clinician's view of those.
- **Result:** red-flag recall went from about 0.45 to 0.85 for all agents. Reward moved: base 0.03 to 0.29 (always-urgent floor 0.28), full v2 -0.57 to -0.15. Under-triage stayed at 0.40 to 0.48 for the fine-tuned agents (`results/qwen35-2b-sft.md`, runs `-m2`).
- **Tells us:** the earlier "SFT makes it worse" was partly measurement. The remaining gap is a decision problem: the agents reveal the red flags but still under-triage, and the held-out emergencies are mostly decided by labs, vitals and exam findings, which our agents never ask for.
- **Next:** author lab-, vitals- and exam-driven cases (different conditions from the held-out set) and add test-result, vitals and exam questions to the screening battery; retrain; re-score.

## 20. Concealed-emergency cases (v3) did not help (2026-10-25)
- **Tried:** 60 cases (19 emergency, 18 urgent, 12 routine, 11 self-care) with mild openings and red flags only revealed by six standard screening questions, plus benign cases with alarming openings (`data/pilot/bundles/b05.yaml`, `cases/train-v3/`);
  trained Qwen3.5-2B on 301 episodes for 348 steps (loss falls; cost about $1.4 by my estimate).
- **Result:** held-out reward -0.35 (v2 -0.15), under-triage 0.48, no emergency answers at all. Controls 0.85 correct.
- **Tells us:** hiding the red flag in the opening was not the main issue. The cases are decided by explicit alarm statements; the held-out ones by lab values and findings. The checklist-style screening also locked the agent into six fixed symptom questions.
- **Not verified:** whether more diverse screening or lab-driven cases fix it.

## 21. Cases decided by labs, vitals and exam, written and gated; not trained yet (2026-10-25)
- **Tried:** 46 cases (18 emergency, 12 urgent, 8 routine, 8 self-care; `data/pilot/bundles/b06.yaml`, `cases/train-v4/`) whose label depends on a lab value, vital signs or an exam finding, with a vague or mild opening.
  Every case is screened with nine standard questions: the six symptom questions of entry 20 plus recent tests, vital signs and examination. Conditions and numbers are my own, chosen to differ from the sealed held-out set (which I read only for the audit in entry 18, so overlap in topic is possible; unchecked).
- **Result:** 46 of 46 pass the gate (mean 9 questions, mean reward 1.06). The gate's reward floor for authored episodes dropped from 0.8 to 0.7, because nine questions cost 0.27 on their own. `data/sft-claude-v4.jsonl` (333 episodes) and `configs/sft-claude-v4-qwen35-2b.yaml` are ready.
- **Not verified:** that training on this fixes under-triage. The retrain (about $2) is held until the Modal budget is split with the other thread.

## 22. A much larger authored training set: 1,148 episodes from 82 conditions (2026-10-25)
- **Tried:** wrote a library of 98 clinical conditions (`data/conditions/`, 24 to 25 per acuity) and a generator (`casebank.py`) that draws many patients from each: age, sex, one of three openings, one wording per hidden fact, lab and vital numbers inside ranges,
  and the nine screening questions (six symptom questions plus tests, vitals and exam) in varied wording and order. Emergencies and urgent cases open mild or neutral (a test enforces no alarm words); benign cases include alarming-sounding openings (chest pain, palpitations, faint, panic).
  Many decisions rest on labs, vitals or exam. Conditions are my own and I did not read `cases/heldout`, so topic overlap with it is possible by chance and unchecked.
- **Split:** by condition, every 6th per acuity is dev. Train: 1,148 cases from 82 conditions (`cases/train-v5/`, `data/sft-claude-v5.jsonl`). Dev: 160 cases from 16 conditions (`cases/dev-v5/`, `data/sft-claude-v5-dev.jsonl`).
- **Result:** all 1,308 episodes pass the gate (no under-triage label, all red flags asked, mean 9 questions, mean reward 0.98). Acuity mix 26 / 24 / 26 / 24% (emergency / urgent / routine / self-care), 2.3 red-flag facts per emergency or urgent case,
  695 distinct opening messages, age 12 to 91. Stats in `results/casebank-v5-stats.md`.
- **Tells us:** the set has 82 genuinely different conditions (was 30 complaints), but each is expanded about 14 times by rewording and number changes, so the real diversity is the 82, not the 1,148. Not clinician-reviewed.
- **Not verified:** that training on it helps held-out; no run yet (Modal budget is held). Whether the fixed nine-question pattern still limits the agent is untested: question order and wording vary, the topics do not.
- **Next:** retrain Qwen3.5-2B on `data/sft-claude-v5.jsonl` (config to be added with the run), validate on the dev split, then score on held-out.

## 23. Reasoning-free, forced-tool training was the wrong setup; reasoning SFT fixes the format, not the under-triage (2026-11-16)
- **Found:** two flaws behind entries 18 to 22. (1) Every earlier eval forced `tool_choice=any` and used thinking off, which also suppressed reasoning in the base model (the GSM8K thread saw base go from 34.8% to 70.9% on that change). (2) The SFT data was template-authored: nine fixed questions and no reasoning text. Dev loss on the v5 template data rose from 0.179 (step 240) to 0.206 (step 480), so I stopped that run.
- **Tried:** sampled Qwen3-30B-A3B (thinking on, auto tool choice) on the v5 cases, 2 episodes per case (2,296 train, 160 dev). Gate: correct, not under-triaged, reward >= 0.5 (dropping the "asked every red flag" rule, which only rewarded the fixed checklist). Yield 718 of 2,296 with the old gate was 72% self-care; with the new gate classes balance (capped at 250 each; routine 137 because the teacher over-triages). A teacher prompt telling it to probe tests, vitals and exam did not raise yield (1 of 41 on emergency and urgent cases), so I dropped it.
  Trained Qwen3.5-2B on 887 episodes with the reasoning in the target (lr 5e-5, A10; the 3 h cap ended it at about step 380 of 402; checkpoint 300 used).
- **Result:** `results/think-v5-qwen35-2b.md`. Held-out reward 0.07 (0.17) against 0.22 for base with thinking on and 0.28 for always-urgent; under-triage 0.33; 3.3 questions. Controls 0.55 (0.11) against -0.08 for base.
- **Tells us:** the earlier tables understated the base model, and reasoning removes the no-decision episodes, but the student inherits the teacher's short questioning and under-triages the held-out emergencies. Not verified that this is the cause.
- **Next:** gate on minimum questions and on asking for tests, vitals and exam; a stronger or differently prompted teacher; train further (dev loss still falling); consider RL on the environment reward once SFT is stable. Another thread's audit (`docs/data-audit.md`) lists the data-side gaps.
- **Cost notes:** teacher generation about $8 of L40S by my estimate, training about $4 (A10), scoring about $1 in the final one-container design; two-server scoring on Modal looped on cold starts and wasted about $2.7. Modal's own billing summary read $27.93 afterwards. Modal accounting: use `modal billing summary`, the local ledger misses other threads.

## 24. Sanity check on GSM8K with tools: SFT works, GRPO did not (2026-11-02)
- **Tried:** the whole stack on a known task (`docs/sanity-gsm8k.md`): Qwen3.5-2B, calculator + submit tools, 500 test problems.
- **Result:** base 34.8%, after SFT on 1,121 self-sampled correct episodes 45.6%, after 60 GRPO steps 35.2% (SE about 2.2). Train reward 0.49 to 0.56, flat.
- **Tells us:** SFT, vLLM LoRA serving, Inspect eval and trace upload all work on Qwen3.5-2B. Our GRPO setup runs but does not yet learn; about half of training episodes were truncated.
- **Not verified:** why. No training transcripts were kept. Learning rate, truncation and the evaluated checkpoint are the suspects.
- **Next:** one more GRPO attempt only after saving rollouts and fixing truncation; do not start triage RL before RL improves on this task.

## 25. Correction to entry 24: forced tool calls had crippled the GSM8K baseline (2026-11-03)
- **Tried:** re-scored base, SFT v1 and SFT v2 on 300 test problems with `tool_choice=auto` instead of `any`.
- **Result:** base 70.9% (±2.7), SFT v1 43.7%, SFT v2 44.3% (stop turn works: 298 of 298). The 34.8% to 45.6% "gain" in entry 24 came from comparing against a no-reasoning baseline; the SFT data were tool-call-only, so SFT removed reasoning.
- **Tells us:** the stack runs end to end, but nothing is yet shown to *improve* a model. The eval and the data must use the same decoding as the RL rollouts. Kernels used: SFT v2 ran with SDPA + flash-linear-attention + Liger on an A10 (3.9 s/step vs 8 s/step on L4 with the fallback path); the `KERNELS` line was not captured in the Modal log window.
- **Next:** GRPO from the base model with `tool_choice=auto`, scored against 70.9%.

## 26. GRPO from base improves GSM8K 70.9% to 80.0% (2026-11-03)
- **Tried:** GRPO from the base model, `tool_choice=auto`, mixed-pass-rate problem filter, 50 steps planned (see `docs/sanity-gsm8k.md`).
- **Result:** checkpoint-40 scores 80.0% (±2.4, 285 scored, 15 errored) vs base 70.9% (±2.7) on the same 300 test problems. Train reward about 0.5 to about 0.55 to 0.83.
- **Tells us:** the stack (TRL GRPO + vLLM colocate + LoRA + Inspect eval) can improve a small model on a known task, so RL on the triage environment is worth trying. One seed, not the final checkpoint.
- **Not verified:** the same gain with thinking on; seed variance; why 15 episodes errored.
- **Live tracking:** Trackio needs a Gradio Space, which needs HF PRO (402 on free). The `TRACKIO_SPACE_ID` hook is in `triage_gym.live` for when a server exists.

## 27. Triage GRPO built; base Qwen3.5-2B re-scored with auto tool choice (2026-11-03)
- **Built:** `triage_gym.rl` (GRPO from base, LoRA, simulator and matcher on a remote Qwen3-30B-A3B vLLM), `rl_tools.py` (TRL 1.17.1 runs tool calls one episode at a time; our `ask` makes two network LLM calls, so the loop is patched to run a round in a thread pool, asserting the exact TRL source), `gpu/triage_eval.py` (held-out eval, `tool_choice=auto`).
- **Smoke:** 2 GRPO steps on 16 cases ran end to end (simulator reached, tool calls made after step 1, checkpoint saved). Step times 77 s and 211 s for 8 episodes, so the real step time is unmeasured.
- **Result:** base on the 60 held-out cases, auto tool choice, zero-shot prompt, plain persona, one episode each (59 scored): reward -0.14 (SE 0.17), correct 47.5%, under 17%, over 25%, red-flag recall 0.81, 6.1 questions, 10% no decision. Logs: run `triage-base-auto`.
  Not comparable with entry 17's base (0.03 reward, 62% correct): that used forced tool calls, the checklist prompt and the older matcher.
- **Not run:** the full GRPO. Modal metered spend was $23.19 of the $25 cap, so it waits for a budget decision.
