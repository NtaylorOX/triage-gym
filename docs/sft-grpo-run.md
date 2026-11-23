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

## What decides the run length (estimates, unverified until the smoke run reports timings)
Kaggle stops a session at 12 h. Earlier smoke runs measured about 250 s per GRPO step (2 cases x 8 episodes), so 60 steps is about 4.2 h plus a dev eval every 5 steps. SFT on about 1.8k episodes for 2 epochs is a guess of 1 to 2 h. Install and servers take about 15 minutes. Training stops by itself after `TIME_BUDGET_H` and the final evaluation (base, SFT, SFT+GRPO on 80 dev cases each) still runs. If the first steps are slower than expected, lower `STEPS`.

## Not yet verified
- Whole notebook on Kaggle (a smoke run was queued behind Kaggle's GPU queue when this was written).
- TRL continuing GRPO from a loaded SFT adapter (`CONTINUE_FROM_SFT = True`); the fallback is `False` (fresh LoRA on the base model).
- Resume on Kaggle. Locally checked: the backup uploads checkpoints and the files download back for resume.
