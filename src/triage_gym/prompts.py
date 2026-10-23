"""Agent system-prompt variants for the prompted baselines (roadmap step 3).

All variants keep the ASK / DISPOSE protocol from `actions.py`; they differ in how much guidance the
agent gets. Prompts are tuned on dev cases only, never on the held-out set.
"""

from __future__ import annotations

from triage_gym.actions import AGENT_SYSTEM_PROMPT

CHECKLIST = """
Before you decide, make sure you have asked about:
- how and when it started, how severe it is, and whether it is getting worse;
- other symptoms alongside it (breathing, sweating, nausea, weakness, confusion, fever);
- anything that could be serious but that patients often leave out or play down;
- relevant history (existing conditions, medicines, smoking).
Patients often downplay symptoms. If something serious has not been ruled out, ask about it directly.
When unsure between two levels, choose the more urgent one.
"""

PROMPTS: dict[str, str] = {
    "zero_shot": AGENT_SYSTEM_PROMPT,
    "checklist": AGENT_SYSTEM_PROMPT + CHECKLIST,
}


def get_prompt(name: str) -> str:
    try:
        return PROMPTS[name]
    except KeyError:
        raise ValueError(f"unknown prompt {name!r}; choose from {sorted(PROMPTS)}") from None
