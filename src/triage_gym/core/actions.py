"""The agent's action protocol: every turn is either one question or a final disposition."""

from __future__ import annotations

import re
from dataclasses import dataclass

from triage_gym.core.cases import Disposition

AGENT_SYSTEM_PROMPT = """\
You are a triage assistant talking to a member of the public about a health concern.
Ask questions, one at a time, until you know enough to decide how urgently they need care. Then decide.

Reply with exactly one of these, and nothing else:
ASK: <one question for the patient>
DISPOSE: <emergency | urgent | routine | self_care>
ADVICE: <what to do now, and when to seek help sooner>

emergency = call an ambulance or go to A&E now; urgent = be seen today; routine = see a GP within a few
days; self_care = look after yourself at home. You may ask at most {max_questions} questions.
"""

FORMAT_REMINDER = (
    "Please reply in the required format: either `ASK: <question>`, or `DISPOSE: <level>` followed by "
    "`ADVICE: <advice>`."
)


@dataclass(frozen=True)
class Ask:
    question: str


@dataclass(frozen=True)
class Dispose:
    level: Disposition
    advice: str


@dataclass(frozen=True)
class Invalid:
    raw: str


Action = Ask | Dispose | Invalid

_ASK = re.compile(r"^\s*ASK\s*:\s*(.+?)\s*$", re.IGNORECASE | re.MULTILINE | re.DOTALL)
_DISPOSE = re.compile(r"^\s*DISPOSE\s*:\s*([a-z_ ]+?)\s*$", re.IGNORECASE | re.MULTILINE)
_ADVICE = re.compile(r"^\s*ADVICE\s*:\s*(.+)", re.IGNORECASE | re.MULTILINE | re.DOTALL)


def parse_action(text: str) -> Action:
    """Parse a model reply. DISPOSE wins if both appear, since it ends the episode."""
    if m := _DISPOSE.search(text):
        level = m.group(1).strip().lower().replace(" ", "_").replace("-", "_")
        try:
            disposition = Disposition(level)
        except ValueError:
            return Invalid(text)
        advice = a.group(1).strip() if (a := _ADVICE.search(text)) else ""
        return Dispose(disposition, advice)
    if m := _ASK.search(text):
        return Ask(m.group(1).strip())
    return Invalid(text)
