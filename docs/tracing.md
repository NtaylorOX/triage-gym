# Tracing every generated text

Problem: the Qwen3-30B teacher ended 18% of its episodes with no decision, and nobody could say why, because the
Inspect logs lived in a git-ignored folder on a container that was gone. Rule from now on: **no run without logs
that outlive the container**, and one place to read them.

## Choice (free, no account needed)

| Layer | Tool | What it gives |
|---|---|---|
| Source of truth | Inspect `.eval` logs | Every message, every model call (agent, simulated patient, matcher, judge), score and error. Already produced by every eval. |
| Durable copy | Private HF dataset `NTaylor/triage-gym-traces` (`TRIAGE_TRACES_REPO`) | Survives Modal containers and cloud sessions. `tracing push --watch 60` re-uploads every minute during a run. |
| Browse transcripts | `inspect view --log-dir logs/...` | Best episode viewer; refreshes while a local eval runs. |
| Compare runs, traces, curves | MLflow 3 (`tracking` extra), local sqlite store | One run per eval log (metrics, axes as params, per-episode table) and one **trace per episode** with a span per model call, timings and token counts. TRL training can report to it too. |

Why MLflow over TensorBoard: TensorBoard only plots scalars; it cannot show text, traces or compare eval runs.
Keep TensorBoard for training curves (the Hub renders them). Why not LangSmith: its free tier is a hosted cap on
traces and the data leaves our machines; Langfuse and W&B are the same trade. MLflow is open source and runs offline.
Limit to be honest about: MLflow runs on Niall's machine, not as a hosted server, so Modal runs reach it through the HF
copy (pull, then import). Live view during a Modal run is the pushed logs, refreshed on the `--watch` interval, not a
streaming feed. A hosted MLflow server would fix that; none is free and unverified options are not assumed here.

## Workflow

Push and pull need a Hugging Face login with access to the dataset: `hf auth login` or `HF_TOKEN`. `tracing runs` lists the run ids that exist (today: `teacher-diagnostic`, `teacher-forcetool`).

```
# run an eval so its logs are pushed every 60 s and again at the end, even on failure (also on Modal)
uv run python -m triage_gym.evals.tracing run teacher-forcetool -- src/triage_gym/envs/task.py --model <agent> ...   # log dir is logs/teacher-forcetool
# or push logs you already have
uv run python -m triage_gym.evals.tracing push logs/teacher-forcetool --run-id teacher-forcetool
# anywhere: why did episodes end without a decision?
uv run python -m triage_gym.evals.tracing diagnose logs/teacher-forcetool/*.eval
# local machine: pull, then browse
uv run python -m triage_gym.evals.tracing pull teacher-forcetool --dest logs/pulled
uv run inspect view --log-dir logs/pulled/inspect/teacher-forcetool
uv sync --extra tracking && make traces        # import logs/ and open the MLflow UI
```

`diagnose` splits no-decision episodes into `out_of_turns` (kept asking), `invalid_format` (last reply was not an
action), `invalid_then_asking` (some invalid replies or a rejected `dispose`, then questions) and `error`.
Training: set `MLFLOW_TRACKING_URI` (for example `sqlite:///mlruns.db`) and `train.py` also reports to MLflow.

## What was run
Offline only: tests (`tests/test_tracing.py`) and a demo on three scripted episodes through Inspect's mock model,
imported into a local MLflow 3.17 UI where the three traces appeared. Not yet run: `push`/`pull` against the Hub,
the `train.py` MLflow switch, or any real model episodes.
