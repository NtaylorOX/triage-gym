# Baselines (step 3)

## What has been run
Only the scripted **floor** baselines, on the 3 synthetic dev cases: `results/floor-baselines.md`,
regenerate with `uv run python -m triage_gym.baselines`. They never ask, so they show what the
benchmark gives for free. With 3 cases these numbers only show the code works; they say nothing about
difficulty. "Always emergency" scores well because 2 of the 3 dev cases are emergencies, so the case
set needs more non-emergency cases before the floors mean anything.

## What has not been run
Prompted LLM baselines. No model access in the session that wrote the harness, so none of the numbers
below exist yet. Plan, one cell per row, on `cases/dev` first and never tuning on `cases/heldout`:

| prompt | persona | pressure |
|---|---|---|
| zero_shot | plain | none |
| checklist | plain | none |
| best prompt | each persona | none |
| best prompt | plain | each pressure |

```
uv run inspect eval src/triage_gym/task.py --model <agent> \
  --model-role simulator=<model> --model-role matcher=<model> --model-role judge=<model> \
  -T prompt=checklist -T persona=minimiser --epochs 3 --log-dir logs/<agent>
uv run python -m triage_gym.robustness logs/<agent>/*.eval --axis persona --baseline plain
```

Models to try (TODO(you): confirm which are reachable on your free GPU/API options and their licences):
one small open-weight model (the later SFT/RL base), one larger open-weight model, and one frontier API
model as a ceiling reference. Keep the simulator, matcher and judge fixed across agents, then swap the
judge once as a robustness check.
