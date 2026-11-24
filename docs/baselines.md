# Baselines (step 3)

## What has been run
Only the scripted **floor** baselines, on the 20 synthetic dev cases (6 emergency, 5 urgent, 5 routine,
4 self care): `results/floor-baselines.md`, regenerate with `uv run python -m triage_gym.evals.baselines`.
They never ask, so they show what the benchmark gives for free.

**Finding: reward v1 favoured over-triage.** Under v1, "always emergency" had the highest mean reward
(0.73) with zero undertriage. Two causes: over-triage was never punished (+0.5 one level over, 0 two or
more), and cases with no red flags paid the red-flag bonus (+0.5) for free. An RL agent would learn to
say "emergency" and ask nothing.

**Applied 2026-10-23 as a default while Niall was away (revertible): reward v2.** Over-triage by two or
more levels is -0.5, and the red-flag bonus is only paid on cases that have red flags. Both are
constants in `scoring.py`; setting `OVER_TRIAGE_FAR = 0.0` and `BONUS_ONLY_WITH_RED_FLAGS = False`
restores v1. Floor results under v2 are in `results/floor-baselines.md`: "always emergency" falls to
0.36 (overtriage 0.60), "always urgent" to -0.02. It is still the best floor, so a trained agent should
be judged against two bars: reward above 0.36 **and** a lower overtriage rate. This is a clinical
trade-off (how much is a needless emergency referral worth?), so Niall should confirm or change it.
Any baseline numbers produced before this change used v1 and must be rerun.

**Reward v3 (2026-10-24, Niall: "fix it").** v2 still paid +0.5 for one level of over-triage, and "always urgent"
scored 0.52 on held-out, above every trained agent. v3 makes over-triage cost half the matching under-triage
penalty: one level over -0.5, two or more -1.0 (`OVER_TRIAGE_NEAR`, `OVER_TRIAGE_FAR` in `scoring.py`). Floors under
v3 are in `results/floor-baselines*.md`. Parameters were chosen on the train and dev gold distributions, not on held-out.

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
uv run inspect eval src/triage_gym/envs/task.py --model <agent> \
  --model-role simulator=<model> --model-role matcher=<model> --model-role judge=<model> \
  -T prompt=checklist -T persona=minimiser --epochs 3 --log-dir logs/<agent> \
  --max-connections 3 --max-tasks 2
uv run python -m triage_gym.evals.robustness logs/<agent>/*.eval --axis persona --baseline plain
```

### Rate limits (NVIDIA free tier)
NVIDIA's free tier allows roughly 40 requests a minute, shared by the agent, simulator, matcher and judge.
Same settings as `multiturn-reliance-evals` (`evals/run.py`): Inspect's own limiter and backoff, no custom code.
Requests in flight is about `max-tasks x max-connections`, so keep both small. Inspect retries 429s with
exponential backoff; Failed tasks can be resumed with `inspect eval-retry`.

```
--max-connections 3 --max-tasks 2
```

Models to try (TODO(you): confirm which are reachable on your free GPU/API options and their licences):
one small open-weight model (the later SFT/RL base), one larger open-weight model, and one frontier API
model as a ceiling reference. Keep the simulator, matcher and judge fixed across agents, then swap the
judge once as a robustness check.
