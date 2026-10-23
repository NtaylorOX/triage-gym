# Baselines (step 3)

## What has been run
Only the scripted **floor** baselines, on the 20 synthetic dev cases (6 emergency, 5 urgent, 5 routine,
4 self care): `results/floor-baselines.md`, regenerate with `uv run python -m triage_gym.baselines`.
They never ask, so they show what the benchmark gives for free.

**Finding: the reward favours over-triage.** "Always emergency" has the highest mean reward (0.73) on
these cases, ahead of "always urgent" (0.23), with zero undertriage. Two causes: over-triage is never
punished (+0.5 one level over, 0 two or more), and cases with no red flags give full red-flag recall
(+0.5) for free. An RL agent would learn to say "emergency" and ask nothing. Proposed fix, not yet
applied because it is a clinical trade-off for Niall: make over-triage by two or more levels negative
(for example -0.5), and give no red-flag bonus on cases that have none. Until then, always report
undertriage and overtriage rates next to reward.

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
