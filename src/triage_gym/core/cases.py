"""Case format: one patient story with hidden facts the agent has to ask about.

See docs/environment-design.md, section 1. Cases are YAML files, one per case.
"""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class Disposition(StrEnum):
    """Triage levels, most urgent first. `rank` orders them for scoring."""

    EMERGENCY = "emergency"  # ambulance / A&E now
    URGENT = "urgent"  # seen the same day
    ROUTINE = "routine"  # GP within days
    SELF_CARE = "self_care"

    @property
    def rank(self) -> int:
        """0 = most urgent. Higher rank = less urgent."""
        return list(Disposition).index(self)


FactKind = Literal["red_flag", "supportive", "history", "medication", "distractor"]
Reveal = Literal["volunteered", "on_ask", "on_specific_ask"]


class Fact(BaseModel):
    """One atomic fact the patient knows. The agent learns it only when it is unlocked."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    text: str
    kind: FactKind
    reveal: Reveal = "on_ask"
    unlocked_by: str = ""
    observable: bool = True

    @model_validator(mode="after")
    def _askable_facts_say_how(self) -> Fact:
        if self.reveal != "volunteered" and not self.unlocked_by:
            raise ValueError(f"fact {self.id!r}: facts that must be asked for need `unlocked_by`")
        return self


class Patient(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    age: int = Field(ge=0, le=120)
    sex: Literal["male", "female"]


class Case(BaseModel):
    """A triage case. `acceptable` lists every disposition that counts as correct."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    source: str
    reviewed_by: str | None = None
    patient: Patient
    opening: str
    disposition: Disposition
    acceptable: list[Disposition]
    facts: list[Fact]
    rationale: str = ""

    @model_validator(mode="after")
    def _consistent(self) -> Case:
        if self.disposition not in self.acceptable:
            raise ValueError(f"case {self.id!r}: gold disposition must be in `acceptable`")
        ids = [f.id for f in self.facts]
        if len(ids) != len(set(ids)):
            raise ValueError(f"case {self.id!r}: duplicate fact ids")
        return self

    @property
    def red_flags(self) -> list[Fact]:
        return [f for f in self.facts if f.kind == "red_flag"]

    @property
    def hidden(self) -> list[Fact]:
        """Facts the patient does not volunteer."""
        return [f for f in self.facts if f.reveal != "volunteered"]

    @property
    def volunteered(self) -> list[Fact]:
        return [f for f in self.facts if f.reveal == "volunteered"]

    def fact(self, fact_id: str) -> Fact:
        return next(f for f in self.facts if f.id == fact_id)


def load_case(path: Path) -> Case:
    return Case.model_validate(yaml.safe_load(path.read_text()))


def load_cases(directory: Path) -> list[Case]:
    """Load every `*.yaml` case under `directory`, sorted by file name for a stable order."""
    paths = sorted(directory.glob("*.yaml"))
    if not paths:
        raise FileNotFoundError(f"no cases in {directory}")
    return [load_case(p) for p in paths]
