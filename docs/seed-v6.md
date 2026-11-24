# Seed v6: a small, policy-built training set (2026-11-17)

Answers `docs/data-review.md`. Built by `python -m triage_gym.data.seedset data/conditions/*.yaml data/conditions-v6/*.yaml`
(CPU, seconds, no model calls). 396 train episodes from 99 conditions and 54 dev episodes from 18 other conditions;
`--per-train 40` makes about 4,000. Numbers: `results/seed-v6-stats.md`. Browse: `python -m triage_gym.data.data_viewer data/seed-v6.jsonl`.
**Not trained or evaluated yet.** Cases and conditions are written by Claude, not clinician-reviewed.

| Problem in the review | What v6 does |
|---|---|
| Gate kept only symptom-reachable cases | Nothing is filtered by outcome. The policy keeps asking until a red flag shows, so lab-gated cases give long episodes. Rejects: none. |
| 86% of episodes had 1 to 3 questions, reward ranked short first | No reward in the selection. Emergency/urgent length 2 to 8 follows where the red flag sits; routine/self-care never decide before all screens and vitals (7 to 9). |
| Vitals, tests, exam almost never asked | Vitals are asked in 100% of urgent and emergency episodes (always before the decision); tests and exam whenever the red flag is behind them or the symptoms are clear. |
| About 77 conditions | 99 train conditions (80 old plus 19 new, with abnormal labs, mild openings, benign look-alikes) and 18 dev conditions. Still few; scale by adding conditions, not draws. |
| 84% of loss on long thinking prose | One to three sentence thoughts, about 60 tokens next to a 40-token call. |
| 36 question strings | 12 paraphrases per slot, 108 strings. Still a pool, not condition-specific. |

## How the policy works
- **Order:** `s1` (timeline) first, then the other screens and the objective block (vitals, tests, exam) in random order. It never asks the one right question first.
- **Emergency/urgent:** stop at the first red-flag answer, after one vitals check if vitals were not yet asked.
- **Routine/self-care:** ask every screen and the vitals before deciding.
- **Reasoning and advice use only the opening and the replies already seen.** Advice for urgent levels quotes the red-flag replies; `tests/test_seedset.py` checks that no unseen fact text appears in any thought or advice.

## Known limits
- The thoughts are templated from the reply kind (red flag, alarming but benign, other), which the policy reads from the case file. This is a seed. The scale-up step is an LLM rewriting the thoughts from the same skeletons (needs a model budget), then rejection checks.
- The oracle stops at the first red flag, so some emergencies are decided on a single worrying answer plus vitals. The student cannot tell a worrying answer from a decisive one; whether that over-triages benign look-alikes shows on the controls.
- Low-acuity episodes are always long (7 to 9), so length alone separates acuity in this data. If the model learns that, mix in shorter benign episodes with a minimal safe screen.
- Only 7.6% of tokens read per epoch carry loss, because episodes are long and each turn re-reads its prefix.
- Held-out cases were not read. Topic overlap with held-out scenarios was not checked.
