# Brief-reasoning SFT data (2026-11-25)

Why: the long Kaggle SFT-then-GRPO run had 60 to 88% of GRPO episodes cut off at the 4,096-token whole-episode cap. The SFT data teaches long thinking before every call. DoctorAgent-RL (arXiv 2505.19630) used a short per-question note instead. So the reasoning of both SFT sets was rewritten as a short structured note. Questions, patient replies, levels, advice and tools are untouched, so the real MTMedDialog dialogues, the emergency cases and the question variety stay as they were.

Note format (one line, about 30 to 100 tokens): `Leading: <hypotheses>. Evidence: <what matters so far>. Next: <what this question tests>.` The final turn ends `Decision: <level> because <reason>`.

## Token lengths, before and after

Qwen3.5-2B tokenizer, thinking on, as `train.py` renders it. "Rollout" is everything after the opening prompt (model turns plus patient replies), the part the GRPO cap counts. Raw numbers: `docs/sft-brief-stats-before.json` and `-after.json`; recompute with `python -m triage_gym.data.sft_stats <files>`.

| Set | Episodes | Reasoning tokens per turn, median (p95) | Rollout tokens, median (p95) |
|---|---|---|---|
| Synthetic, before (`sft-think`) | 887 | 326 (523) | 1,527 (2,467) |
| Synthetic, after (`sft-brief`) | 645 | 51 (66) | 566 (865) |
| MTMedDialog, before | 911 | 57 (75) | 718 (1,168) |
| MTMedDialog, after (Hub only) | 528 | 44 (61) | 641 (1,013) |

Dev sets: synthetic 107 to 59 episodes, MTMed validation 63 to 26. Distinct questions are unchanged in kind (about 95% of asks are unique in both sets). Samples: `docs/sft-brief-samples.md`.

## Read this before training on it

- **Fewer episodes than before.** A check drops any episode whose notes cite a number the patient had not yet said. The free NVIDIA endpoint then rate-limited the regeneration, so 645 of 887 synthetic and 528 of 911 MTMed episodes passed. Emergency cases kept: 204 of 250 synthetic, 5 of 9 MTMed. The caches are on the Hub, so a rerun resumes.
- **Hindsight leaks remain.** The notes were written by an LLM that saw the whole dialogue. The number check only catches numbers. In the samples some notes still name a finding (for example "shoulder tip pain") one turn before the patient reports it, which teaches the model to invent evidence. `brief_reasoning --per-turn` makes one call per turn with the answer hidden and cannot leak. It is implemented and unit-tested but **not run at scale**: the endpoint rate-limited it. Best way to finish: run it against a local vLLM server (no rate limit) and then build the set again.
- The notes are unvalidated LLM text, like the labels. Rewriter models: nemotron-3.5-lightning-30b-a3b and nemotron-3-nano-omni-30b-a3b-reasoning on NVIDIA's hosted endpoint, thinking off (see `data/sft-brief.meta.json`). No vLLM was involved, and no tool choice was forced.
- **Shorter data does not by itself fix the cutoffs.** Even the old data never exceeded 3.6k rollout tokens, yet GRPO hit the cap, so the SFT model's own sampled replies were longer than the data. Whether the brief set fixes it is untested; no GPU training was run.
- The synthetic episodes are short (median 3 questions then a decision), which this change does not touch.
