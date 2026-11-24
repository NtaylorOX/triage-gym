from pathlib import Path

import pytest

from triage_gym.core.cases import Case, load_cases

DEV = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "cases"


@pytest.fixture
def chest_pain() -> Case:
    return next(c for c in load_cases(DEV) if c.id == "chest-pain-001")


@pytest.fixture
def sore_throat() -> Case:
    return next(c for c in load_cases(DEV) if c.id == "sore-throat-001")
