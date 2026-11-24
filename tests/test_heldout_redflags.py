from pathlib import Path

import pytest

from triage_gym.core.cases import load_case
from triage_gym.data.heldout_redflags import MARK, apply_tags


def test_apply_tags_marks_rationale_once_and_rejects_unknown_ids() -> None:
    case = load_case(next(Path("tests/fixtures/cases").glob("*.yaml")))
    fid = case.facts[0].id
    tagged = apply_tags(apply_tags(case, [fid]), [fid])
    assert tagged.fact(fid).kind == "red_flag"
    assert tagged.rationale.count(MARK) == 1
    with pytest.raises(ValueError):
        apply_tags(case, ["nope"])
