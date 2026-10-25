# triage-gym

A triage agent that learns which questions to ask, trained with RL against simulated patients, with a robustness benchmark as its evaluation backbone. Early design stage.

## Running the harness

```
make install
uv run inspect eval src/triage_gym/task.py --model <agent> \
    --model-role simulator=<model> --model-role matcher=<model> --model-role judge=<model> \
    -T protocol=tools -T persona=minimiser -T pressure=reassure -T wording=typos -T format=structured \
    --max-connections 3 --max-tasks 2   # NVIDIA free tier ~40 req/min, see docs/baselines.md
uv run python -m triage_gym.robustness logs/*.eval --axis persona --baseline plain
```

Not yet run against real models. The dev cases in `cases/dev/` are synthetic and not clinically reviewed.

Experiment history: `docs/experiment-log.md`. Other entry points: `triage_gym.baselines` (floor baselines, `--balance` for gold mix), `triage_gym.sft_data` (SFT data from Inspect logs),
`triage_gym.trl_env` (TRL `environment_factory` adapter). See `docs/`.
