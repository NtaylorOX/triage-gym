# Why the trained triage models do not beat base: data review (2026-11-17)

CPU only, nothing trained. Data reviewed: `data/sft-think-v5.jsonl` (887 teacher episodes with reasoning, PR #16)
and `data/sft-claude-v5.jsonl` (1,148 scripted episodes, the earlier audit in `docs/data-audit.md`), the eval
logs of PR #16 (Hub dataset `NTaylor/triage-gym-traces`, folders `runs/box-*-heldout`), and the case files.
Numbers come from `python -m triage_gym.data.data_review` and the viewer (`python -m triage_gym.data.data_viewer`).
Held-out cases were read only to understand the eval, never used for training.

## Browse the data

```
uv run python -m triage_gym.data.data_viewer data/sft-think-v5.jsonl --out viewer/think-v5.html
```

One HTML file, no server. Green text is trained (loss), grey is masked. Filters: condition, gold level,
outcome, number of questions, reward, "never asked vitals, tests or exam". Each episode also lists every fact the
patient could have given, so you can see what the agent did not ask about.

## Ranked problems

**1. The gate keeps only episodes where symptom questions were enough, so the data never teaches asking for
labs, vitals or an exam.** (highest impact, measured)
Of the 66 emergency training cases whose red flag is behind a test, vitals or exam question, 16 (24%) survived
rejection sampling; of the 228 where symptom questions reach it, 148 (65%) did. Urgent is the same (21% vs 69%).
In the kept emergency episodes the teacher asked about tests in 3% and vitals in 11%; the exam question never (keyword match on the question text). The
teacher missed the lab-gated emergencies, got under-triaged and was dropped, so what is left is the lucky cases.
The held-out set is the opposite: in 27 of 27 "E" vignettes the labs, vitals or exam are there to be asked for
(161 of 456 held-out facts are test results, for example a sodium of 124).

**2. The data teaches stopping after 2 to 3 questions.** (measured)
86% of episodes (767 of 887) have 1 to 3 questions; emergency average is 2.2. Two causes: the reward charges
0.03 per question and the gate keeps the best 2 per case, so shorter wins ties (mean reward 1.15 at one question,
0.76 at eight); and the teacher itself stops early. The student copies it: 3.3 questions on held-out against 6.7
for base with thinking, and under-triage rises (0.33 vs 0.20; 20 vs 12 of 60 cases). Half of the 20 student
under-triages are cases where labs were available and it asked for them in only 3 of 10; the other half are
symptom-only vignettes it decided on after about 3 questions.

**3. Even asking is not enough: the scripted SFT asked for labs and still missed.** (measured, cause unverified)
Of the 30 held-out cases where labs, vitals or exam facts exist, the v5 template model asked for them in all 30
(24 it got right, 6 it under-triaged). So in those 6 it saw the numbers and still decided too low.
Training "tests" facts are short prose (for example "normal ECG, no murmur"); held-out ones are values with
reference ranges. Whether the training data shows abnormal values to interpret was not checked.

**4. The effective sample is about 77 conditions, and the label is a function of the condition.**
887 episodes come from 631 cases and 77 conditions; 256 cases appear twice. Within a condition only wording and
numbers change, and each condition has one level. The model can learn "condition, therefore level" from the
opening line. The Claude-authored train style (12-word facts, fixed topic prompts) differs from the held-out
vignettes (scattered 8-word facts, labs), so held-out is a real distribution shift.

**5. 84% of the loss is on the teacher's thinking prose, and only 16% on the actions.** (measured on 60 episodes)
Per episode about 1,600 tokens are trained out of 7,500 read (22%). The thinking is Qwen3-30B planning aloud ("I
need to ask one question at a time...", often listing five questions then asking one). That teaches style, and
the dev loss (0.56, still falling) mostly measures predicting that prose, not triage skill. Rising dev loss was
the warning sign in v5; here a falling dev loss is not evidence of better triage either.

**6. The student cannot beat a teacher we never measured.** (not run)
There is no held-out score for the Qwen3-30B teacher with the training prompt (the one earlier diagnostic had
9 of 60 no-decision episodes). If the teacher is near floor on held-out, imitating it caps the student there.

**7. The comparison is too noisy to show a gain or a loss.** (measured)
60 cases, one episode each, standard error about 0.17 reward; reasoning SFT 0.07, base with thinking 0.22 and the
always-urgent floor 0.28 are within noise. The 0.55 control score is flattered because controls match the
authored train style. "Does not beat base" currently means "no evidence either way".

**8. Possible train/inference mismatch on thinking.** (unverified)
Training prompts keep earlier turns' `<think>` blocks in the history (a turn-2 prompt contains one closed and one
open block). Whether the vLLM and Inspect path at eval sends earlier reasoning back is not verified. Worth
checking in one eval trace.

## Checked and fine
- Loss mask: completion only; the system prompt, tool schemas and patient replies are masked (see the viewer).
- Chat template: prefix-stable for every turn in the viewer build (it raises otherwise). Thinking block rendered as
  `<think>` then the call, closing turn present.
- Class balance: 250 emergency, 250 urgent, 196 self-care, 191 routine, fine, but within each class skewed as in
  problem 1.
- Held-out leakage: `sft_data.py` refuses `cases/heldout*`, and the teacher episodes use train cases. Topic
  overlap between train conditions and held-out scenarios was not checked.

## What I would change first (no GPU needed to start)
1. Fix the gate before regenerating: drop the per-question cost from the ranking (or require at least one
   vitals, tests or exam question before any emergency or urgent disposal), and report survival by case type.
2. Make lab-gated cases the majority of urgent and emergency training cases, with abnormal values and reference
   ranges, matching the shape of held-out facts without using them.
3. Train on a short rationale plus the action rather than 350 tokens of planning; or mask the reasoning and train
   the call only, and compare.
4. Score the teacher on held-out, and run 3 to 5 episodes per case for every agent so differences of 0.1 are
   visible. Both need GPU, so they wait for budget.
5. Add `data_review` numbers to the data build as a gate: questions-per-episode spread, share asking vitals,
   tests, exam, survival by case type.
