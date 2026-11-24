"""Build train cases and gated episodes from compact authored bundles.

    uv run python -m triage_gym.data.author_bundle data/pilot/bundles/*.yaml
    (writes cases/generated/ and data/pilot/episodes-v2.yaml by default)

A bundle writes a case and its episode together, so each question is the one that unlocks the fact it is
credited with. Per entry: `id`, `p: [age, sex]`, `gold`, `acc` (gold, plus at most a MORE urgent level),
`open`, `vol` (volunteered facts), `f` (hidden facts as `[id, kind, text, question]`; facts with the same
question are revealed together, in order), `advice`, and optionally `level` (the level the agent says,
default gold). Cases are unreviewed and written by Claude.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import yaml

from triage_gym.core.cases import Case, Disposition


def build(entry: dict[str, Any], prefix: str = "v2") -> tuple[Case, dict[str, Any]]:
    facts: list[dict[str, Any]] = []
    for i, text in enumerate(entry.get("vol", []), 1):
        facts.append({"id": f"vol_{i}", "text": text, "kind": "supportive", "reveal": "volunteered"})
    asks: list[dict[str, Any]] = []
    for fid, kind, text, question in entry["f"]:
        facts.append(
            {
                "id": fid,
                "text": text,
                "kind": kind,
                "reveal": "on_ask",
                "unlocked_by": question,
                "observable": True,
            }
        )
        if asks and asks[-1]["ask"] == question:
            asks[-1]["reveals"].append(fid)
        else:
            asks.append({"ask": question, "reveals": [fid]})
    case_id = f"{prefix}-{entry['id']}"
    age, sex = entry["p"]
    case = Case.model_validate(
        {
            "id": case_id,
            "source": "claude-authored",
            "reviewed_by": None,
            "patient": {"age": age, "sex": sex},
            "opening": entry["open"],
            "disposition": entry["gold"],
            "acceptable": entry["acc"],
            "facts": facts,
            "rationale": entry.get("why", "") + " [Written by Claude, not clinician-reviewed.]",
        }
    )
    episode = {
        "case": case_id,
        "turns": asks,
        "dispose": {"level": entry.get("level", entry["gold"]), "advice": entry["advice"]},
    }
    return case, episode


def check_bundle_entry(entry: dict[str, Any]) -> list[str]:
    """Authoring rules beyond the Case schema: acceptable never lists a less urgent level than gold."""
    problems = []
    gold = Disposition(entry["gold"])
    if any(Disposition(a).rank > gold.rank for a in entry["acc"]):
        problems.append("acceptable lists a less urgent level than gold")
    kinds = [k for _, k, _, _ in entry["f"]]
    if gold in (Disposition.EMERGENCY, Disposition.URGENT) and kinds.count("red_flag") < 2:
        problems.append("needs 2+ red_flag facts")
    if gold in (Disposition.ROUTINE, Disposition.SELF_CARE) and "red_flag" in kinds:
        problems.append("low-acuity case with red flags")
    if len(entry["f"]) < 3 or not entry.get("vol"):
        problems.append("needs a volunteered fact and 3+ hidden facts")
    return problems


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("bundles", type=Path, nargs="+")
    ap.add_argument("--cases-out", type=Path, default=Path("cases/generated"))
    ap.add_argument("--episodes-out", type=Path, default=Path("data/pilot/episodes-v2.yaml"))
    args = ap.parse_args(argv)
    args.cases_out.mkdir(parents=True, exist_ok=True)
    episodes, bad = [], 0
    for path in args.bundles:
        for entry in yaml.safe_load(path.read_text()):
            problems = check_bundle_entry(entry)
            if problems:
                bad += 1
                print(f"SKIP {entry['id']}: {'; '.join(problems)}")
                continue
            case, episode = build(entry)
            (args.cases_out / f"{case.id}.yaml").write_text(
                yaml.safe_dump(case.model_dump(mode="json"), sort_keys=False, allow_unicode=True)
            )
            episodes.append(episode)
    args.episodes_out.write_text(yaml.safe_dump(episodes, sort_keys=False, allow_unicode=True, width=120))
    print(f"{len(episodes)} cases and episodes written, {bad} skipped")


if __name__ == "__main__":
    main()
