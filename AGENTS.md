# Agent guide

Instructions for AI coding agents (Claude Code, Codex, Cursor, ...) working in this repo.
`CLAUDE.md` imports this file, so keep the rules here.

## What this is
A triage agent that learns which questions to ask, trained with RL against simulated patients, with a
robustness benchmark as its evaluation backbone. Design: `docs/environment-design.md`. Plan: `ROADMAP.md`.

## How we work
- One roadmap step at a time. Stop for the owner's review after each step; don't build ahead.
- The agent drafts code, the owner reviews it. Explain non-obvious choices in the PR body.
- Small PRs, one concern each. `make check` must pass before every push: there is no GitHub Actions CI
  for now (Actions is unavailable on the owner's account), so checks run locally and via the pre-commit hook.
- Commits are authored with the owner's git identity:
  `git config user.name "Niall Taylor"` and
  `git config user.email "49034323+NtaylorOX@users.noreply.github.com"`.
- **No AI attribution anywhere**: no `Co-Authored-By` trailers, no "Generated with Claude Code" lines,
  no session links, in commit messages, PR titles, PR descriptions or code comments.

## Rules that must hold
- **No real patient data**, ever. Cases are synthetic or from published vignettes with a checked licence.
- **Held-out set is sealed.** Nothing under `cases/heldout/` is used for training, prompt tuning, case
  templates or few-shot examples. Report held-out numbers only from a full, logged run.
- **Honest results.** Say what was run vs only written. Never invent numbers. Every reported number
  links to an Inspect log or a committed results file.
- **Verify before claiming.** Licences, prices and API details from third-party pages are marked
  `(unverified)` until checked against the primary source.
- **No secrets in the repo.** API keys go in `.env` (git-ignored) or CI secrets.
- **Not medical advice.** Anything public (model cards, demos, blog posts) says the model is a research
  artefact and must not be used for real triage.

## Code conventions
- Python 3.11+, `uv` for environments, `src/` layout, package `triage_gym` with subpackages `core`, `envs`, `data`,
  `training` (incl. `runkit`), `evals`, `gpu`, `sanity` (see README). New modules go in the subpackage that owns the concern.
- Type hints everywhere; `mypy --strict` passes. `ruff` for lint and format.
- Tests run offline by default: mock model calls. Mark tests that need a GPU `gpu`, a paid/remote API
  `api`, or that are slow `slow`.
- Seeds are explicit arguments, never global state, so episodes are reproducible.
- Scoring code is pure and deterministic; LLM calls (simulator, matcher, judge) sit behind small
  interfaces so they can be swapped and cached.

## Commands
```
make install                 # uv sync
make hooks                   # install the pre-commit hook that runs make check
make check                   # ruff, ruff format, mypy --strict, pytest (skips gpu and api tests)
```
