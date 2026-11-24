"""Apply the red-flag tags in `cases/heldout/redflag_tags.json` to the held-out cases (UNVALIDATED).

    uv run python -m triage_gym.data.heldout_redflags

No clinician has reviewed the tags. Claude (the coding assistant) read each urgent or emergency case
and listed the hidden facts that point towards the gold urgency; reassuring negatives are not tagged.
Tagged cases say so in `rationale`, so report red-flag recall on this set as provisional. This only
annotates the evaluation set; it never feeds training, prompts or case design. Re-running is safe.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from triage_gym.core.cases import Case, load_case

MARK = "red_flag tags: assigned by Claude, not clinician-validated"


def apply_tags(case: Case, ids: list[str]) -> Case:
    unknown = set(ids) - {f.id for f in case.facts}
    if unknown:
        raise ValueError(f"{case.id}: unknown fact ids {sorted(unknown)}")
    facts = [f.model_copy(update={"kind": "red_flag"}) if f.id in ids else f for f in case.facts]
    note = case.rationale if MARK in case.rationale else f"{case.rationale} [{MARK}]"
    return case.model_copy(update={"facts": facts, "rationale": note})


def apply_all(folder: Path) -> int:
    tags: dict[str, list[str]] = json.loads((folder / "redflag_tags.json").read_text())
    tags.pop("_note", None)
    unknown_cases = set(tags) - {p.stem.removeprefix("sinai-") for p in folder.glob("sinai-*.yaml")}
    if unknown_cases:
        raise ValueError(f"tags for unknown cases: {sorted(unknown_cases)}")
    tagged = 0
    for path in sorted(folder.glob("sinai-*.yaml")):
        ids = tags.get(path.stem.removeprefix("sinai-"), [])
        case = apply_tags(load_case(path), ids)
        path.write_text(yaml.safe_dump(case.model_dump(mode="json"), sort_keys=False, allow_unicode=True))
        tagged += bool(ids)
    return tagged


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--folder", type=Path, default=Path("cases/heldout"))
    print(f"tagged {apply_all(ap.parse_args(argv).folder)} cases")


if __name__ == "__main__":
    main()
