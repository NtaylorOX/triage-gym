# triage-gym

A small language model that **learns which questions to ask** before it triages a patient, trained with reinforcement
learning against simulated patients, and a **robustness benchmark** that measures whether it can be trusted when patients
are vague, anxious, downplay symptoms, or push for reassurance.

> **Research artefact, not medical advice.** Nothing here may be used for real triage. All cases in this repository are
> synthetic or come from published vignettes with a checked licence. No real patient data, ever.

> **Interim, work in progress.** This is a personal research project, shared while it is still unfinished. Results are
> from small models, single seeds and small samples. Gold labels and red-flag tags were written by an LLM and have **not**
> been reviewed by a clinician. Read every number as provisional and check the linked log or results file.

## The idea

A patient opens with a short complaint. The agent can `ask` one question at a time and finally `dispose`: **emergency,
urgent, routine or self-care**. Patients only reveal hidden facts (including red flags) when asked about them, so a good
agent has to ask the right questions, not just the cheapest ones. Reward is reference-based (not verifiable like maths):
correct level, an asymmetric penalty for under-triage, a bonus for finding red flags, a small cost per question.

```mermaid
flowchart LR
    subgraph ENV["Environment (core, envs)"]
        C[Case: story + hidden facts<br/>+ red flags + gold level] --> E[Episode]
        M[Fact matcher<br/>which facts does this question unlock?] --> E
        S[Patient simulator<br/>personas, social pressure] --> E
        E --> R[Reward]
    end
    subgraph TRAIN["Training (training)"]
        D[(Synthetic + public dialogue data)] --> SFT[SFT warm-start<br/>LoRA]
        SFT --> RL[GRPO against the simulator]
        RL --> A[Triage agent]
    end
    subgraph EVAL["Evaluation (evals)"]
        B[Robustness benchmark<br/>persona, pressure, wording, format]
        H[Sealed held-out vignettes]
    end
    ENV <--> RL
    A --> B
    A --> H
    A -.planned.-> I[Interpretability<br/>what does it attend to when it asks?]
    A -.planned.-> P[Interactive app]
```

Three outputs, in this order of priority: the **robustness benchmark** (the evaluation backbone), the **trained agent**,
and, still planned, **interpretability** of the model and an **interactive app** around it.

## Status

Honest labels: written is not the same as run. Details and numbers live in `docs/experiment-log.md` and `results/`.

| Part | State |
|---|---|
| Environment: cases, personas, matcher, simulator, scoring, Inspect harness, TRL tool adapter | built, unit-tested offline |
| Prompted and floor baselines | run on small samples (`results/`) |
| SFT warm-start and GRPO on a small model | run at small scale on Modal and Kaggle; the run scripts are new (`docs/run-scripts.md`) and unverified on a GPU |
| Sealed held-out set (60 published vignettes) | converted; red-flag tags are LLM-written and unvalidated |
| Robustness benchmark at scale, interpretability, app | planned |

Some docs and configs refer to private Hugging Face repos (checkpoints, archived datasets) and Kaggle/Modal resources.
They are not part of this repository, so the links will not resolve for you.

## Layout

```
src/triage_gym/
  core/       the domain: cases, personas, prompts, scoring, matcher, simulator, episode state machine
  envs/       adapters that expose an episode to Inspect (env, task) and to TRL (trl_env, rl_tools)
  data/       building and checking datasets: case bank, seed set, SFT episodes, MTMedDialog, held-out conversion
  training/   SFT and GRPO entry points (train, rl) and `runkit/`, the config-driven run used by scripts/
  evals/      baselines, robustness summaries, scorers, trace tooling
  gpu/        compute helpers: job specs, Modal / Kaggle launchers, vLLM servers, checkpoint sync
  sanity/     a GSM8K check of the training stack
scripts/      thin entry points: pipeline.py, sft.py, grpo.py, eval.py, serve.py
configs/      YAML for each run (run-*.yaml are the script configs)
cases/        YAML cases (train, dev, sealed heldout)
notebooks/    walkthroughs and the Kaggle launcher; no logic lives here
docs/         design notes; results/ holds committed result files
```

## Quick start

```
make install          # uv sync
make check            # ruff, format, mypy --strict, pytest (offline, no GPU)
```

Run the harness against a model:

```
uv run inspect eval src/triage_gym/envs/task.py --model <agent> \
    --model-role simulator=<model> --model-role matcher=<model> --model-role judge=<model> \
    -T protocol=tools -T persona=minimiser -T pressure=reassure -T wording=typos -T format=structured
uv run python -m triage_gym.evals.robustness logs/*.eval --axis persona --baseline plain
```

Train (SFT, then GRPO, then a dev evaluation of base vs SFT vs SFT+GRPO), on Kaggle 2xT4 or a local GPU:

```
python scripts/pipeline.py --config configs/run-kaggle-t4x2.yaml --smoke     # a few steps first
```

See `docs/run-scripts.md` for Kaggle secrets, the second-PC simulator setup and resuming a run.

## Licence and data

Code and the synthetic cases are MIT (`LICENSE`). The sealed held-out vignettes come from a third party under their own MIT
licence, see `THIRD_PARTY_NOTICES.md`. No model weights or real consultation data are included.

## Rules

- The held-out set under `cases/heldout/` is sealed: never used for training, prompt tuning or templates.
- Every reported number links to a log or a committed results file; anything unchecked is marked `(unverified)`.
- Checks run locally (`make check`, pre-commit); there is no GitHub Actions CI for now. See `AGENTS.md`.

## Where to read next

`docs/environment-design.md` (cases, personas, reward) · `docs/training-recipe.md` · `docs/grpo-training-flow.md` ·
`docs/run-scripts.md` · `data/CATALOG.md` · `docs/baselines.md` · `docs/data-audit.md` · `docs/experiment-log.md` · `ROADMAP.md`
