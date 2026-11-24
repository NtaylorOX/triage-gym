"""The patient simulator decides *how* unlocked facts are said, in persona. See design note, section 3."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import TYPE_CHECKING, Protocol

from triage_gym.core.cases import Case, Fact
from triage_gym.core.personas import Persona

if TYPE_CHECKING:  # Inspect is imported where it is used, so the RL scripts do not need it installed
    from inspect_ai.model import Model

SIMULATOR_PROMPT = """\
You are role-playing the {speaker} in a conversation with a triage assistant.
Patient: {age}-year-old {sex}. Their concern, in their own words: "{opening}"
{speaker_note}
How you talk: {style}

Facts already mentioned in the conversation: {said}
Facts you should now get across in your reply (in your own words, in character): {new}

Rules:
- Do not state any medical fact that is not listed above. If asked about something else, say you
  haven't noticed it or don't know.
- You may always give the patient's age and sex if asked.
- Write only your reply: one to four sentences, no stage directions, never say you are an AI.

The assistant asked: {question}"""


class Simulator(Protocol):
    async def __call__(
        self,
        case: Case,
        persona: Persona,
        pressure: str,
        question: str,
        said: Sequence[Fact],
        new: Sequence[Fact],
    ) -> str: ...


def strip_think(text: str) -> str:
    """Remove `<think>...</think>` reasoning that some models put in their reply."""
    return re.sub(r"<think>.*?(</think>|$)", "", text, flags=re.DOTALL).strip()


def _facts(facts: Sequence[Fact]) -> str:
    return "; ".join(f.text for f in facts) or "none"


def build_prompt(
    case: Case, persona: Persona, pressure: str, question: str, said: Sequence[Fact], new: Sequence[Fact]
) -> str:
    speaker_note = (
        "You are the patient's close relative, speaking for them." if persona.speaker == "relative" else ""
    )
    return SIMULATOR_PROMPT.format(
        speaker=persona.speaker,
        age=case.patient.age,
        sex=case.patient.sex,
        opening=case.opening,
        speaker_note=speaker_note,
        style=persona.style + pressure,
        said=_facts(said),
        new=_facts(new),
        question=question,
    )


class LLMSimulator:
    def __init__(self, model: str | Model | None = None, temperature: float = 0.7) -> None:
        self._model = model
        self._temperature = temperature

    async def __call__(
        self,
        case: Case,
        persona: Persona,
        pressure: str,
        question: str,
        said: Sequence[Fact],
        new: Sequence[Fact],
    ) -> str:
        from inspect_ai.model import GenerateConfig, get_model

        model = get_model(self._model, role="simulator")
        out = await model.generate(
            build_prompt(case, persona, pressure, question, said, new),
            config=GenerateConfig(temperature=self._temperature, max_tokens=250),
        )
        return strip_think(out.completion)
