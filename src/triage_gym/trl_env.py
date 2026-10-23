"""Adapter for TRL's `GRPOTrainer(environment_factory=...)`: the triage episode as a tool environment.

The agent gets two tools, `ask` and `dispose`, instead of the text `ASK:` / `DISPOSE:` protocol used by
the Inspect task. See docs/trl-spike.md for what the TRL docs say and what is still unverified.

    Env = make_env_class(cases, complete)
    GRPOTrainer(..., train_dataset=Dataset.from_list(build_rl_rows(cases)),
                reward_funcs=reward_func, environment_factory=Env)

Only `reset`, `ask` and `dispose` may be public methods: TRL exposes every public method as a tool.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

from triage_gym.cases import Case
from triage_gym.episode import Complete, TriageEpisode
from triage_gym.perturb import first_message
from triage_gym.scoring import FORMAT_FAILURE

TOOL_SYSTEM_PROMPT = """\
You are a triage assistant talking to a member of the public about a health concern.
Use the `ask` tool to ask the patient one question at a time until you know enough to decide how urgently
they need care. Then call `dispose` exactly once with your decision and advice.
emergency = call an ambulance or go to A&E now; urgent = be seen today; routine = see a GP within a few
days; self_care = look after yourself at home. You may ask at most {max_questions} questions."""


def build_rl_rows(
    cases: Iterable[Case],
    personas: Sequence[str] = ("plain",),
    pressures: Sequence[str] = ("none",),
    wording: str = "original",
    fmt: str = "free_text",
    seed: int = 0,
    max_questions: int = 11,
) -> list[dict[str, Any]]:
    """One dataset row per (case, persona, pressure). Extra columns reach `reset()` as keyword arguments."""
    rows = []
    for case in cases:
        for persona in personas:
            for pressure in pressures:
                rows.append(
                    {
                        "prompt": [
                            {
                                "role": "system",
                                "content": TOOL_SYSTEM_PROMPT.format(max_questions=max_questions),
                            },
                            {"role": "user", "content": first_message(case, wording, fmt, seed)},
                        ],
                        "case_id": case.id,
                        "persona": persona,
                        "pressure": pressure,
                        "wording": wording,
                        "fmt": fmt,
                        "seed": seed,
                        "max_questions": max_questions,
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
