# Qwen3.5-2B: base vs SFT on Claude-authored episodes (2026-10-25)

One episode per case, plain persona, tool protocol with `force_tool=true`, checklist prompt, no judge. Simulator, matcher: Qwen3-30B-A3B-FP8 on vLLM (Modal).
Agent: Qwen3.5-2B served by vLLM with LoRA adapters. Standard errors in brackets. Logs: private HF dataset `NTaylor/triage-gym-traces`, runs `q35-<agent>-<set>`.
- **base**: no fine-tuning.
- **smoke**: 30 steps on 108 episodes (`runs/sft-claude-qwen35-2b-smoke`).
- **v2**: 189 steps (3 epochs) on 181 episodes (`runs/sft-claude-v2-qwen35-2b`, checkpoint-189).

## Held-out (60 Mount Sinai vignettes: 28 emergency / 14 urgent / 10 routine / 8 self-care)

| agent | reward | balanced | correct | undertriage | overtriage | red-flag recall | questions |
|---|---|---|---|---|---|---|---|
| always urgent (floor) | 0.28 | 0.02 | 0.63 | | | | 0 |
| base | 0.03 (0.13) | -0.20 | 0.62 (0.06) | 0.10 | 0.28 | 0.46 | 9.0 |
| smoke | -0.57 (0.17) | -0.50 | 0.40 (0.06) | 0.45 | 0.13 | 0.46 | 5.6 |
| v2 | -0.57 (0.17) | -0.22 | 0.42 (0.06) | 0.52 (0.07) | 0.07 | 0.44 | 4.6 |

## Controls (40 low-acuity cases: 21 routine / 19 self-care)

| agent | reward | balanced | correct | undertriage | overtriage | questions |
|---|---|---|---|---|---|---|
| always routine / self-care (floor) | 0.29 / 0.30 | 0.25 / 0.33 | 0.53 / 0.65 | | | 0 |
| base | -0.63 (0.12) | -0.65 | 0.20 (0.06) | 0.00 | 0.78 | 8.5 |
| smoke | 0.12 (0.14) | 0.13 | 0.57 (0.08) | 0.15 | 0.28 | 5.4 |
| v2 | 0.73 (0.07) | 0.73 | 0.93 (0.04) | 0.03 | 0.05 | 4.8 |

Episodes ending without a decision: base 1, smoke 1, v2 0 (of 200 each).

## Reading
- The base model over-triages (78% on controls) and does fine on held-out only because most held-out cases are urgent.
- SFT fixes the controls (0.93 correct) but on held-out it under-triages in half the cases (0.52) and does not ask more red-flag questions (recall 0.44, same as base). It still scores below the always-urgent floor.
- The controls were also written by Claude, like the training episodes, so the control result is likely flattering (shared style). The held-out set is the harder, independent test.
- One run per case; differences under about 0.25 reward are within noise (SE 0.13 to 0.17). The v2 versus smoke gap on held-out reward is zero.
