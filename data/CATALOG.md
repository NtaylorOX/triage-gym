# Data catalogue

Rule: **code and small configs are versioned by git only, with no version suffix in a filename. Datasets that are large, private or
superseded live on the Hugging Face Hub** in the private dataset repo `NTaylor/triage-gym-data`, versioned by git tag.
Every label below is a reference label, not clinically validated. Research artefact, not medical advice.

Hub revision for everything archived so far: **`v2-2026-11-24`**; the brief-reasoning sets and their rewrite caches are at **`v4-2026-12-01`** (`v3-2026-11-25` is the superseded first pass)
(`huggingface-cli download NTaylor/triage-gym-data --repo-type dataset --revision v2-2026-11-24 --include "archive/*"`).
When a dataset changes, regenerate it, upload it to the Hub under a new tag, and update its row here. Do not add a `-v6` file to git.

## In git (current)

| Dataset | Path | Size | How it was made | Used for |
|---|---|---|---|---|
| Training cases | `cases/train/` | 1,148 cases, 82 conditions | `python -m triage_gym.data.casebank data/conditions/*.yaml` (98 conditions written by Claude, unreviewed; dev conditions never appear in train) | GRPO environment; case source for the SFT episodes |
| Dev cases | `cases/dev/` | 160 cases, 16 conditions not in train | same command | early stopping and the dev evaluation |
| Sealed held-out set | `cases/heldout/` | 60 published vignettes (MIT, attribution in its README) | `triage_gym.data.heldout_convert`; red-flag tags written by Claude, unvalidated | final reported numbers only. Never train, tune or template from it |
| Held-out controls | `cases/heldout-controls/` | 40 low-acuity cases | written by Claude, synthetic | same sealed rule |
| Condition library | `data/conditions/` | 98 conditions | written by Claude | input of `casebank` |
| Authored episodes | `data/pilot/episodes.yaml`, `episodes-dev.yaml` | one authored episode per case | `casebank` | input of `episode_gate` |
| Synthetic SFT episodes | `data/sft-think.jsonl`, `data/sft-think-dev.jsonl` | 887 and 107 episodes | teacher model with reasoning, from the training and dev cases only | SFT warm-start (`configs/sft-qwen35-2b.yaml`, the run scripts) |
| Brief-reasoning SFT episodes | `data/sft-brief.jsonl`, `data/sft-brief-dev.jsonl` | 828 and 101 episodes | `triage_gym.data.brief_reasoning --per-turn` over the synthetic set above: only the reasoning is rewritten to a short note, one call per turn so it cannot see the answer (`docs/sft-brief.md`, `data/sft-brief.meta.json`) | SFT warm-start with short reasoning (`configs/sft-qwen35-2b-brief.yaml`, not run yet) |
| Test fixtures | `tests/fixtures/cases/` | 21 hand-written cases | written by hand | unit tests only |

Case ids and file names inside `cases/train` and `cases/dev` still start with `v5-`; the SFT episodes refer to them by id, so they were left as they are.

## On the Hub only

| Dataset | Hub path (revision `v2-2026-11-24`) | How it was made | Used for |
|---|---|---|---|
| MTMedDialog SFT episodes | `current/sft/mtmed-sft-data.zip` (train 911, val 63 episodes, plus the synthetic file) | `triage_gym.data.mtmed` unpack, label, build. Labels and reasoning LLM-written, unvalidated. **Derived from machine-translated real consultations, upstream licence unchecked: keep the repo private** | SFT with the run scripts; the Kaggle dataset `triage-gym-cases` holds the same files |
| MTMedDialog brief-reasoning episodes | `current/sft/mtmed-brief.train.jsonl`, `mtmed-brief.val.jsonl` (revision `v4-2026-12-01`; 786 and 57 episodes) | the MTMedDialog SFT episodes with the reasoning rewritten by `triage_gym.data.brief_reasoning`. Same licence caveat: keep private | SFT with short reasoning |
| Current SFT snapshot | `current/sft/sft-think*.jsonl` | copy of the git files above | reproducibility |
| Older SFT sets | `archive/data/sft-claude*.jsonl`, `sft-v3.*`, `sft.*`, `sft-modal.*` | earlier generations of the authored and teacher episodes | earlier experiments in `docs/experiment-log.md` |
| Seed sets | `archive/data/seed-*.jsonl`, `archive/data/seed-hand/`, `archive/cases/seed-*`, `archive/data/conditions-v6/` | seed sets for earlier SFT experiments (retired; see the old `docs/seed-*.md` in git history) | experiment-log only |
| Older case sets | `archive/cases/train`, `train-v2`, `train-v3`, `train-v4` | earlier synthetic training cases | experiment-log only |
| Older authored episodes | `archive/data/pilot/` | pilot bundles and episode files up to the previous generation | experiment-log only |

Entries in `docs/experiment-log.md` name the old paths as they were when the run happened; look them up under `archive/` at the revision above.
