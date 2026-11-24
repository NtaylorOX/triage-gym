# TRL multi-turn rollout spike

Read on 2026-10-23 from the TRL docs (`GRPO trainer` and `OpenEnv Integration` pages, `main`/latest
version; the pages named v1.13 to v1.16 while being read). Nothing was installed or run. Anything
about training stability, speed or memory is **unverified** and needs an actual run.

## What the docs say
- `GRPOTrainer` has an `environment_factory` argument. The trainer makes one environment instance per
  generation, runs the multi-turn loop itself (generate, parse tool calls, run them, append the result,
  generate again), and stops when the model stops calling tools or `max_completion_length` is reached.
- The environment class needs a no-argument `__init__`, a `reset(**kwargs)` that receives every dataset
  column as a keyword argument, and **every other public method becomes a tool**, so each needs a
  docstring with `Args:`. A tool that raises is caught and the message is fed back to the model.
- Rewards: a reward function gets `environments` (the instances) and reads state off them, e.g.
  `[env.reward for env in environments]`. Returning `None` skips a sample.
- `max_completion_length` is the total tokens across the whole episode, tool results included.
- vLLM: `use_vllm=True`; `vllm_mode="colocate"` shares one GPU with training (the 1-GPU option) and
  `"server"` needs separate GPUs.
- `rollout_func` is the escape hatch when `environment_factory` doesn't fit; the docs describe it as
  for external agents that own their own loop. The docs' sections on the async trainer are marked
  experimental.
- The docs' examples train Qwen3 0.6B to 1.7B on Wordle-style games, and say small models "improve but
  do not consistently win". Treat a 1 to 4B base as a stretch goal for a harder dialogue task.

## How our environment maps
`src/triage_gym/envs/trl_env.py` wraps the framework-free `TriageEpisode` as a tool environment with two
tools, `ask(question)` and `dispose(level, advice)`. Dataset rows come from `build_rl_rows`. The reward
is `scoring.py`'s `reward`, recomputed after every tool call so an episode with no decision still
scores as a format failure. Tests check the public-method rule and the reward flow offline.

## Decisions this surfaces
1. **Protocol mismatch.** The Inspect task uses a text protocol (`ASK:` / `DISPOSE:`); TRL's loop is
   tool-calling. A model trained with tools must be evaluated with tools. Done: `env_tools.py` is a
   tool-calling variant of the Inspect solver (`-T protocol=tools`), so training and evaluation can use
   the same protocol. SFT data export
   already supports both (`--style text|tool_calls`).
2. **Environment calls are blocking and need a server.** The matcher and simulator are LLM calls inside
   tool methods, one per rollout turn. On one free GPU in colocate mode, those must come from an API or
   another machine, which makes the free-API quota a real constraint. Whether TRL calls tool methods
   concurrently is **unverified**.
3. **Only Qwen-style tool-call parsing is shown in the docs.** The tool-call format depends on the
   model's chat template, so the base model choice and this protocol are linked.

## Next check (needs a GPU session)
Run the docs' smallest example (`examples/grpo_echo`) on a free GPU with the chosen base model, then
swap in `make_env_class` with a fake `complete` function before adding real simulator calls.
