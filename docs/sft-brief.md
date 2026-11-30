# Brief-reasoning SFT data (2026-12-01)

Why: the long Kaggle SFT-then-GRPO run had 60 to 88% of GRPO episodes cut off at the 4,096-token whole-episode cap. The SFT data teaches long thinking before every call. DoctorAgent-RL (arXiv 2505.19630) used a short per-question note instead. So the reasoning of both SFT sets was rewritten as a short structured note. Questions, patient replies, levels, advice and tools are untouched, so the real MTMedDialog dialogues, the emergency cases and the question variety stay as they were.

Note format (one line, about 30 to 100 tokens): `Leading: <hypotheses>. Evidence: <what matters so far>. Next: <what this question tests>.` The final turn ends `Decision: <level> because <reason>`.

## How it was made

`python -m triage_gym.data.brief_reasoning <episodes> --out <file> --per-turn`: **one model call per assistant turn**. The call sees the opening, the earlier questions with their answers, the question being asked, and the original thinking for that turn, but never the answer to the question it is writing the note for. So a note cannot cite a finding the patient has not yet given. A note is redone alone if it fails a gate (three parts present, 20 to 110 tokens, no number the patient has not said yet, no level named in a question note). After two misses the original thinking is dropped from the prompt, because for MTMedDialog it can itself carry hindsight (for example the patient's age, which the student never sees). Replies are cached on disk and 429 rate limits are waited out, so a rerun resumes. Model: nemotron-3-nano-omni-30b-a3b-reasoning on NVIDIA's free hosted endpoint, thinking off (`data/sft-brief.meta.json`). No vLLM, no tool choice forced.

## Token lengths, before and after

Qwen3.5-2B tokenizer, thinking on, as `train.py` renders it. "Rollout" is everything after the opening prompt (model turns plus patient replies), the part the GRPO cap counts. Raw numbers: `docs/sft-brief-stats-before.json` and `-after.json`; recompute with `python -m triage_gym.data.sft_stats <files>`.

| Set | Episodes | Reasoning tokens per turn, median (p95) | Rollout tokens, median (p95) | Distinct questions / asks |
|---|---|---|---|---|
| Synthetic before | 887 | 326 (523) | 1527 (2467) | 2205/2329 |
| Synthetic after | 828 | 58 (70) | 600 (897) | 2038/2143 |
| MTMedDialog before | 911 | 57 (75) | 718 (1168) | 3319/3857 |
| MTMedDialog after | 786 | 54 (65) | 688 (1217) | 2862/3311 |

Dev sets: synthetic 107 to 101 episodes, MTMedDialog validation 63 to 57. Emergency cases kept: 227 of 250 synthetic, 19 in the dev set, and all 9 MTMedDialog emergencies. Samples: `docs/sft-brief-samples.md`.

## Hindsight leaks, measured

Proxy: the share of question notes whose Evidence uses a word (6+ letters) that first appears in the answer to that same question.

| Set | First pass (whole episode in one call) | Per-turn (this data) |
|---|---|---|
| Synthetic | 21.7% | 2.3% |
| MTMedDialog | 37.7% | 8.1% |

Zero notes cite a number the patient had not said. The remaining few percent include coincidental word matches, and for MTMedDialog some hindsight that the original thinking carried. It is a rough proxy, not a validation.

## Limits

- The notes are unvalidated LLM text, like the labels.
- Episodes that still fail the gates after all retries were dropped (59 synthetic, 125 MTMedDialog).
- Shorter data does not by itself fix the cutoffs: the old data never exceeded about 3.6k rollout tokens, yet GRPO hit the cap, so the SFT model's own sampled replies were longer than the data. No GPU training was run on this set.
- The synthetic episodes are short (median 3 questions then a decision); this change does not touch that.
