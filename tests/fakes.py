"""Deterministic stand-ins for the matcher and simulator models, used across offline tests."""

import json
import re
from collections.abc import Sequence

from triage_gym.core.cases import Case, Fact
from triage_gym.core.matcher import apply_persona_rules, matcher_prompt, parse_revealed
from triage_gym.core.personas import Persona
from triage_gym.core.simulator import build_prompt

KEYWORDS = {"spread": "radiation", "sweat": "sweating", "doing": "exertion", "smok": "smoker"}


def fake_complete(prompt: str, temperature: float, max_tokens: int) -> str:
    """Matcher prompts get a JSON id list chosen by keyword; simulator prompts echo the new facts."""
    if prompt.startswith("You decide which facts"):
        question = re.search(r"Question: (.*)", prompt)
        locked = set(re.findall(r"^- (\w+):", prompt, re.MULTILINE))
        q = question.group(1).lower() if question else ""
        return json.dumps({"revealed": [fid for w, fid in KEYWORDS.items() if w in q and fid in locked]})
    new = re.search(r"in character\): (.*)", prompt)
    text = new.group(1) if new else ""
    return "Not that I've noticed." if text == "none" else text


async def async_matcher(case: Case, persona: Persona, question: str, locked: Sequence[Fact]) -> list[str]:
    raw = fake_complete(matcher_prompt(question, locked, persona), 0.0, 200)
    return apply_persona_rules(parse_revealed(raw), case, persona, locked)


async def async_simulator(
    case: Case, persona: Persona, pressure: str, question: str, said: Sequence[Fact], new: Sequence[Fact]
) -> str:
    return fake_complete(build_prompt(case, persona, pressure, question, said, new), 0.7, 250)
