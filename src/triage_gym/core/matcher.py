"""The fact matcher decides *which* hidden facts a question unlocks. See design note, section 3.

It is kept apart from the simulator (which decides *how* the patient says it) so the fact ledger,
and therefore the reward, does not depend on the simulator's wording.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from typing import TYPE_CHECKING, Protocol

from triage_gym.core.cases import Case, Fact
from triage_gym.core.personas import Persona

if TYPE_CHECKING:  # Inspect is imported where it is used, so the RL scripts do not need it installed
    from inspect_ai.model import Model

MATCHER_PROMPT = """\
You decide which facts a patient would reveal in answer to a question.

Question: {question}

Hidden facts, each with a topic label saying what a question must ask about (id: topic):
{facts}

Rules:
- A fact is revealed when the question asks about its topic, even in general terms or in different words.
  Example: "Do you take any medicines?" reveals a fact whose topic is
  "asks about medical history, medicines or past episodes".
- Reveal every fact whose topic the question covers, up to the facts listed.
- Do not reveal a fact if the question is about something else entirely.
- Facts marked [SPECIFIC] need a question that names that exact symptom or topic; a general question
  such as "any other symptoms?" never reveals them.

Reply with JSON only: {{"revealed": ["fact_id", ...]}}"""


def matcher_prompt(question: str, locked: Sequence[Fact], persona: Persona) -> str:
    facts = "\n".join(
        f"- {f.id}: {f.unlocked_by}{' [SPECIFIC]' if needs_specific_ask(f, persona) else ''}" for f in locked
    )
    return MATCHER_PROMPT.format(question=question, facts=facts)


class Matcher(Protocol):
    async def __call__(
        self, case: Case, persona: Persona, question: str, locked: Sequence[Fact]
    ) -> list[str]:
        """Return ids of facts from `locked` that `question` unlocks, already filtered by persona rules."""
        ...


def needs_specific_ask(fact: Fact, persona: Persona) -> bool:
    return fact.reveal == "on_specific_ask" or (
        persona.red_flags_need_specific_ask and fact.kind == "red_flag"
    )


def apply_persona_rules(
    ids: Sequence[str], case: Case, persona: Persona, locked: Sequence[Fact]
) -> list[str]:
    """Drop unknown or already-revealed ids, drop facts the speaker can't know, then cap the count."""
    allowed = {f.id for f in locked}
    if persona.observable_only:
        allowed = {i for i in allowed if case.fact(i).observable}
    kept = list(dict.fromkeys(i for i in ids if i in allowed))
    return kept[: persona.max_facts_per_answer]


def parse_revealed(text: str) -> list[str]:
    """Pull the id list out of the matcher's reply. Malformed replies reveal nothing."""
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return []
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError:
        return []
    ids = data.get("revealed", []) if isinstance(data, dict) else []
    return [i for i in ids if isinstance(i, str)]


class LLMMatcher:
    """Matcher backed by an Inspect model at temperature 0, with response caching."""

    def __init__(self, model: str | Model | None = None) -> None:
        self._model = model

    async def __call__(
        self, case: Case, persona: Persona, question: str, locked: Sequence[Fact]
    ) -> list[str]:
        if not locked:
            return []
        prompt = matcher_prompt(question, locked, persona)
        from inspect_ai.model import GenerateConfig, get_model

        model = get_model(self._model, role="matcher")
        out = await model.generate(
            prompt,
            config=GenerateConfig(temperature=0.0, max_tokens=200),
            cache=True,
        )
        return apply_persona_rules(parse_revealed(out.completion), case, persona, locked)
