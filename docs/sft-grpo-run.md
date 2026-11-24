# SFT then GRPO on Kaggle: how to start and resume the long run

Notebook: `notebooks/kaggle_sft_then_grpo_triage.ipynb` (built by `notebooks/build_kaggle_sft_grpo.py`).
Kaggle kernel: `niallkrebstaylor/triage-sft-then-grpo-mtmeddialog` (private). Data: private dataset
`niallkrebstaylor/triage-gym-cases`, which holds `cases/` and the three `sft/*.jsonl` files.
The SFT data is derived from MTMedDialog (real, machine-translated consultations; upstream licences unchecked),
so keep the dataset and the notebook private. Labels and reasoning in it are LLM-written and unvalidated.

## Start the long run
1. Open the kernel, Session options: Accelerator **GPU T4 x2**, Internet **On**, dataset `triage-gym-cases` attached.
2. Add-ons > Secrets: add `HF_TOKEN` (write access) and tick **Attached** for this notebook. The long run fails in the first minute without it.
3. In the first code cell set `SMOKE = False` (defaults for a long run: 60 GRPO steps, dev eval every 5 steps, 40 early-stopping and 80 final-eval dev cases, SFT 2 epochs with early stopping, `TIME_BUDGET_H = 10.5`).
4. Save Version > Save & Run All, or run the cells interactively. Everything lands in `runs/<RUN_ID>/` and is pushed to `NTaylor/triage-gym-checkpoints` under `kaggle-runs/<RUN_ID>/` at every checkpoint and dev eval, so an interactive session that dies keeps its work.

## Resume after a crash or timeout
Set `RESUME_RUN = "<RUN_ID>"` (printed at the top of the earlier run; also the folder name in the HF repo) and run all. A finished SFT is skipped; an unfinished SFT or GRPO continues from its newest checkpoint (optimiser state included). Early-stopping counters restart; the best adapter so far is kept.

## Smoke run result (2026-11-24, Kaggle 2x T4, `SMOKE = True`, version 2 of the kernel)
It ran end to end in 58 minutes: install and servers, SFT (48 train episodes, 4 optimiser steps), GRPO continuing from the SFT adapter (2 steps), and a base vs SFT vs SFT+GRPO dev evaluation on 8 cases. The first version of this run crashed in SFT on `warmup_ratio` (removed in transformers 5); fixed with `warmup_steps`.
Dev reward on 8 cases (standard error about 0.4 to 0.5, so no real difference is shown): base -0.51, SFT 0.07, SFT+GRPO 0.23. This only shows the pipeline works.
Measured timings (one run, so rough): SFT about 17 s per optimiser step of 8 episodes; GRPO about 850 to 900 s per step including a 4-case dev eval (not the 250 s of earlier runs, since episodes are about 2,000 tokens); final eval about 12 minutes for 8 cases per model.
At those rates 60 GRPO steps would take about 15 hours, which does not fit Kaggle's 12-hour limit: with the time budget the run would stop early (about 30 steps). Choose `STEPS` accordingly, for example 25.

## Not yet verified
- A long run, and resume on Kaggle (the backup upload, the download for resume and an SFT resume were checked locally; the HF backup was off in the Kaggle smoke run because no `HF_TOKEN` secret was attached).
