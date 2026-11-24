# Running training from scripts (Kaggle, local GPU, remote simulator)

Code lives in `src/triage_gym/training/runkit/`; `scripts/*.py` are thin entry points; `configs/run-*.yaml` say where it runs.
The Kaggle notebook (`notebooks/kaggle_launcher.ipynb`) only installs, clones and calls the scripts. The older
notebooks stay as walkthroughs and are not touched.

| script | what it does |
|---|---|
| `scripts/pipeline.py` | servers, SFT, GRPO, final eval, in order, one run folder `runs/<id>/`; finished stages are skipped on a rerun |
| `scripts/sft.py`, `grpo.py`, `eval.py` | one stage each (grpo and eval continue the latest run, or `--run-id`) |
| `scripts/serve.py start\|stop` | vLLM simulator and policy servers; `--host 0.0.0.0 --roles sim` to serve another machine |

Common flags: `--config`, `--smoke` (a few steps), `--run-id`, `--resume` (download the run from the HF repo first),
`--set key=value`. All keys are in `runkit/config.py`.

## Behaviour carried over from the notebook
HF backup after every checkpoint, dev eval and stage end (`kaggle-runs/<id>/`), resume, early stopping on dev reward,
10.5 h time budget (per session), one line of metrics per step, MLflow (local sqlite in the run folder, or live via
`MLFLOW_TRACKING_URI`), `expandable_segments`, vLLM sleep mode, fp16 on T4 and bf16 on newer GPUs.

## Kaggle setup (private repo)
1. GitHub > Settings > Developer settings > Fine-grained personal access tokens > Generate. Resource owner: you. Only select
   repositories: `triage-gym`. Permission: Contents **read-only**. Expiry 30 to 90 days.
2. Kaggle notebook > Add-ons > Secrets: add `GITHUB_TOKEN` (that token), `HF_TOKEN` (write) and tick Attached on each.
3. Attach the private dataset `triage-gym-cases` (it must hold the MTMedDialog `sft-*.jsonl` files or `sft-data.zip`;
   the case YAML comes from the repo).

## Local GPU with the simulator on a second PC
`configs/run-local-5080.yaml`. On the second PC: `python scripts/serve.py start --config configs/run-local-5080.yaml
--roles sim --host 0.0.0.0` and set `sim_url` to its address. Dev evaluation during training is off on one GPU
(`eval_every: 0`); `scripts/eval.py` runs afterwards. The policy server loads adapters by path, so it must run on the
training machine.

## Status
Offline tests pass (`tests/test_runkit.py`). Not run on a GPU: SFT, GRPO, vLLM adapter loading, resume and the
launcher notebook are unverified until a smoke run. The code is the PR 23 notebook ported, not a new recipe.
