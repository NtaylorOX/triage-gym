# Qwen3.5-2B trained on teacher reasoning (2026-11-16)

One episode per case, tool protocol with **auto tool choice** (`force_tool=false`), checklist prompt, no judge, `max_tokens` 6144.
Simulator and matcher: Qwen3-30B-A3B-FP8, thinking off, in the same container as the agent (vLLM 0.32.0, pinned in `eval_box.py`; the transformers and torch versions were not captured).
Agent thinking is on unless the row says `nothink`. Logs: private HF dataset `NTaylor/triage-gym-traces`, folders `runs/box-<agent>-<set>`.
Standard errors in brackets: about 0.15 to 0.17 reward on held-out (n=60) and 0.11 to 0.15 on controls (n=40), so gaps under about 0.3 reward are noise.

- **think-ckpt300**: LoRA on 887 teacher episodes (Qwen3-30B-A3B thinking, auto tools, checklist prompt), reasoning kept in the targets, rejection sampled (correct, not under-triaged, reward >= 0.5, best 2 per case, at most 250 per class). Checkpoint 300 of a run the 3 h cap cut at about step 380; dev loss 0.601, 0.574, 0.563 at steps 100, 200, 300 (still falling).
- **v5sft-ckpt240-nothink**: the earlier template-authored, reasoning-free SFT (dev-loss best checkpoint), run with thinking off.
- **base-think / base-nothink**: Qwen3.5-2B, no fine-tuning.

## Held-out (60 vignettes: 28 emergency / 14 urgent / 10 routine / 8 self-care)

| agent | reward | correct | undertriage | overtriage | red-flag recall | questions | no decision |
|---|---|---|---|---|---|---|---|
| always urgent (floor) | 0.28 | 0.63 | 0.07 | 0.30 | | 0 | |
| base, thinking off | -0.13 (0.17) | 0.50 | 0.15 | 0.25 | 0.86 | 7.3 | 0.10 |
| base, thinking on | 0.22 (0.15) | 0.62 | 0.20 | 0.18 | 0.84 | 6.7 | 0.00 |
| v5 SFT, no reasoning (ckpt 240) | -0.15 (0.17) | 0.53 | 0.28 | 0.10 | 0.95 | 8.7 | 0.08 |
| **reasoning SFT (ckpt 300)** | 0.07 (0.17) | 0.55 | **0.33** | 0.12 | 0.80 | 3.3 | 0.00 |

## Controls (40 low-acuity cases: 21 routine / 19 self-care; floors 0.29 / 0.30)

| agent | reward | correct | undertriage | overtriage | questions | no decision |
|---|---|---|---|---|---|---|
| base, thinking off | -1.05 (0.15) | 0.12 | 0.00 | 0.60 | 6.8 | 0.28 |
| base, thinking on | -0.08 (0.14) | 0.47 | 0.05 | 0.45 | 6.5 | 0.03 |
| v5 SFT, no reasoning | 0.36 (0.12) | 0.78 | 0.00 | 0.20 | 8.3 | 0.03 |
| **reasoning SFT** | **0.55 (0.11)** | 0.80 | 0.07 | 0.12 | 3.7 | 0.00 |

## Reading
- **Fair baseline matters.** With auto tool choice and thinking on, the untouched base scores 0.22 on held-out, near the always-urgent floor (0.28), not the -0.13 it gets with thinking off. Older tables used forced tools and thinking off.
- **Reasoning SFT is not better than base on held-out.** 0.07 versus 0.22 (base, thinking on) and 0.28 (floor); all within noise. It is higher than the reasoning-free SFT (0.07 versus -0.15, about one standard error, so not established).
- **The problem is still under-triage:** 0.33 of held-out cases, the highest of all agents. The model asks only 3.3 questions (the teacher also stopped after about 3), so it often decides before the labs, vitals or exam findings that decide the emergencies. Red-flag recall is the lowest (0.80).
- **Controls improve clearly** (0.55 versus -0.08 for base with thinking, about 3 standard errors): fewer over-triage calls and no missing decisions. The controls were written in the same style as the authored training data, so this may flatter the model.
- **Not verified:** that the short questioning is the cause of the under-triage (a hypothesis from the question counts); whether a later checkpoint or the full 2 epochs would help (the dev loss was still falling); any clinical validity.

## Caveats
One episode per case. Teacher episodes and held-out red flags were produced or tagged by language models and not clinician-reviewed. Held-out cases were not used for training, prompting or case templates. Not medical advice; research artefact only.
Spend: this scoring run ran in one L40S container (0.85 h cap); Modal's metered total for the month was $27.93 afterwards. An earlier two-server attempt wasted about $2.7 (cold-start loops).
