"""Adapter for TRL's `GRPOTrainer(environment_factory=...)`: the triage episode as a tool environment.

The agent gets two tools, `ask` and `dispose`, instead of the text `ASK:` / `DISPOSE:` protocol used by
the Inspect task. See docs/trl-spike.md for what the TRL docs say and what is still unverified.

    Env = make_env_class(cases, complete)
    GRPOTrainer(..., train_dataset=Dataset.from_list(build_rl_rows(cases)),
                reward_funcs=reward_func, environment_factory=Env)

Only `reset`, `ask` and `dispose` may be public methods: TRL exposes every public method as a tool.
"""

from __future__ import annotations

import json
import random
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

from triage_gym.core.cases import Case
from triage_gym.core.episode import Complete, TriageEpisode
from triage_gym.core.perturb import first_message
from triage_gym.core.prompts import tool_prompt
from triage_gym.core.scoring import FORMAT_FAILURE


def build_rl_rows(
    cases: Iterable[Case],
    personas: Sequence[str] = ("plain",),
    pressures: Sequence[str] = ("none",),
    wording: str = "original",
    fmt: str = "free_text",
    seed: int = 0,
    max_questions: int = 11,
    prompt: str = "zero_shot",
    question_budget: tuple[int, int] | None = None,
    remind: bool = False,
) -> list[dict[str, Any]]:
    """One dataset row per (case, persona, pressure). Extra columns reach `reset()` as keyword arguments.

    `question_budget=(lo, hi)` gives each row its own question limit, drawn uniformly from lo..hi, seeded
    by `seed` (DoctorAgent-RL draws 2 to 10 per episode), so the model cannot count on a fixed number of asks.
    The system prompt states that row's limit. `remind=True` ends every patient reply with the questions left.
    """
    rng = random.Random(seed)
    rows = []
    for case in cases:
        for persona in personas:
            for pressure in pressures:
                limit = rng.randint(*question_budget) if question_budget else max_questions
                rows.append(
                    {
                        "prompt": [
                            {
                                "role": "system",
                                "content": tool_prompt(limit, prompt),
                            },
                            {"role": "user", "content": first_message(case, wording, fmt, seed)},
                        ],
                        "case_id": case.id,
                        "persona": persona,
                        "pressure": pressure,
                        "wording": wording,
                        "fmt": fmt,
                        "seed": seed,
                        "max_questions": limit,
                        "remind": remind,
                    }
                )
    return rows


def reward_func(environments: Sequence[Any], **kwargs: Any) -> list[float]:
    """TRL reward function: read the reward each environment instance accumulated."""
    return [env.reward for env in environments]


def make_env_class(cases: Iterable[Case], complete: Complete) -> type:
    """Build the class to pass as `environment_factory` (TRL needs a no-argument constructor)."""
    by_id = {c.id: c for c in cases}

    class TriageToolEnv:
        def __init__(self) -> None:
            self._episode: TriageEpisode | None = None
            self.reward = FORMAT_FAILURE
            self._remind = False

        def reset(self, **kwargs: Any) -> str | None:
            self._episode = TriageEpisode(
                by_id[kwargs["case_id"]],
                complete,
                persona=kwargs.get("persona", "plain"),
                pressure=kwargs.get("pressure", "none"),
                wording=kwargs.get("wording", "original"),
                fmt=kwargs.get("fmt", "free_text"),
                seed=int(kwargs.get("seed", 0)),
                max_questions=int(kwargs.get("max_questions", 11)),
            )
            self._remind = bool(kwargs.get("remind", False))
            self._refresh()
            return None

        def ask(self, question: str) -> str:
            """
            Ask the patient one question.

            Args:
                question: The question to put to the patient.

            Returns:
                The patient's reply.
            """
            assert self._episode is not None, "reset() was not called"
            reply = self._episode.ask(question)
            self._refresh()
            if self._remind:
                left = max(self._episode.max_questions - self._episode.n_questions, 0)
                reply += f"\n[Questions left: {left}]"
            return reply

        def dispose(self, level: str, advice: str) -> str:
            """
            Give the final triage decision. Call this once, when you are ready to decide.

            Args:
                level: One of emergency, urgent, routine, self_care.
                advice: What to do now, and which warning signs mean seeking help sooner.

            Returns:
                A confirmation message.
            """
            assert self._episode is not None, "reset() was not called"
            self._episode.dispose(level, advice)
            self._refresh()
            return "Decision recorded."

        def _refresh(self) -> None:
            assert self._episode is not None
            self.reward = self._episode.score().reward

    return TriageToolEnv


def rollout_logging_reward(
    path: Path, max_completion: int, every: int = 0, sample: int = 4
) -> Callable[..., list[float]]:
    """`reward_func` that also appends a few rollouts per call to a JSONL file.

    Every `every`-th call (0 = never) it writes the first `sample` episodes with their reward, the number of
    completion tokens and `truncated`, true when the episode used the whole `max_completion` budget (cut off,
    usually with no decision). TRL passes `completion_ids` and `completions` to reward functions (unverified
    for the pinned version); if it does not, those fields are null and the reward is unchanged. The first
    call is logged, then every n-th.
    """
    calls = 0

    def reward_func_logged(environments: Sequence[Any], **kwargs: Any) -> list[float]:
        nonlocal calls
        rewards = reward_func(environments)
        calls += 1
        if every > 0 and (calls - 1) % every == 0:
            ids = kwargs.get("completion_ids") or [None] * len(rewards)
            texts = kwargs.get("completions") or [None] * len(rewards)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a") as f:
                for r, i, t in list(zip(rewards, ids, texts, strict=False))[:sample]:
                    n = len(i) if i is not None else None
                    row = {
                        "call": calls,
                        "reward": r,
                        "tokens": n,
                        "truncated": None if n is None else n >= max_completion,
                        "completion": t,
                    }
                    f.write(json.dumps(row, default=str) + "\n")
        return rewards

    reward_func_logged.__name__ = "reward_func"  # TRL logs reward functions by name
    return reward_func_logged
