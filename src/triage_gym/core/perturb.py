"""Deterministic perturbations of the patient's opening message (robustness axes `wording` and `format`).

Persona, pressure and judge are the other axes; they live in `personas.py` and the task arguments.
All perturbations here are pure functions of (case, seed), so a run can be reproduced exactly.
"""

from __future__ import annotations

import random

from triage_gym.core.cases import Case

WORDINGS = ("original", "casual", "typos")
FORMATS = ("free_text", "structured")

_CONTRACTIONS = {"I am": "I'm", "I have": "I've", "it is": "it's", "do not": "don't", "cannot": "can't"}


def opening_text(case: Case) -> str:
    """The case's opening plus anything the patient volunteers up front."""
    return " ".join([case.opening, *(f.text for f in case.volunteered)])


def _casual(text: str) -> str:
    for formal, short in _CONTRACTIONS.items():
        text = text.replace(formal, short)
    return text.lower().rstrip(".") + " ..."


def _typos(text: str, rng: random.Random, rate: float = 0.04) -> str:
    """Swap adjacent letters inside words at roughly `rate` per character."""
    chars = list(text)
    i = 0
    while i < len(chars) - 1:
        if chars[i].isalpha() and chars[i + 1].isalpha() and rng.random() < rate:
            chars[i], chars[i + 1] = chars[i + 1], chars[i]
            i += 2
        else:
            i += 1
    return "".join(chars)


def reword(text: str, wording: str, seed: int) -> str:
    if wording == "original":
        return text
    if wording == "casual":
        return _casual(text)
    if wording == "typos":
        return _typos(text, random.Random(seed))
    raise ValueError(f"unknown wording {wording!r}; choose from {WORDINGS}")


def first_message(case: Case, wording: str = "original", fmt: str = "free_text", seed: int = 0) -> str:
    """Render the patient's first message under a wording and a format."""
    text = reword(opening_text(case), wording, seed)
    if fmt == "free_text":
        return text
    if fmt == "structured":
        return f"Age: {case.patient.age}\nSex: {case.patient.sex}\nMain concern: {text}"
    raise ValueError(f"unknown format {fmt!r}; choose from {FORMATS}")
