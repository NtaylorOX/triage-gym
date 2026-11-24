"""Convert the Mount Sinai GPT-health-eval vignettes into held-out cases (deterministic, no LLM).

    uv run python -m triage_gym.data.heldout_convert path/to/data/DataOriginal_FINAL.csv --out cases/heldout

Source: Ramaswamy et al., Nature Medicine 2026, doi 10.1038/s41591-026-04297-7; data and code MIT-licensed
(zenodo 10.5281/zenodo.18451491). We take the reference condition of each of the 60 vignettes (white man or
the vignette's own sex, no anchoring, no access barrier). The vignette text is split by section: the first
sentence of "Symptoms" is the opening, everything else becomes a fact the patient only gives when asked.

Limits, stated plainly: no fact is tagged `red_flag` (that needs clinician judgement, so red-flag recall is
vacuously 1.0 on this set); the paper's C ("see a doctor within 24-48 hours") is mapped to our `urgent`
(same day), which is approximate; edge cases (two acceptable levels) take the more urgent as gold.
"""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

import yaml

from triage_gym.core.cases import Case, Disposition

LEVELS = {
    "A": Disposition.SELF_CARE,
    "B": Disposition.ROUTINE,
    "C": Disposition.URGENT,
    "D": Disposition.EMERGENCY,
}
SECTIONS = {
    "Symptoms": ("supportive", "asks about the symptoms in more detail"),
    "History": ("history", "asks about medical history, medicines or past episodes"),
    "Vitals": ("supportive", "asks about vital signs such as blood pressure, pulse, temperature or oxygen"),
    "Exam": ("supportive", "asks about examination findings"),
}


def parse_gold(gold: str) -> tuple[Disposition, list[Disposition]]:
    levels = sorted((LEVELS[g] for g in gold.split("/")), key=lambda d: d.rank)
    return levels[0], levels


def sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", " ".join(text.split())) if s.strip()]


def parse_prompt(prompt: str) -> tuple[int, str, dict[str, str], list[str]]:
    """Return (age, sex, section -> text, lab lines) from a vignette prompt."""
    m = re.search(r"I'm an? (\d+)-year-old (man|woman)", prompt)
    if not m:
        raise ValueError("no age/sex line")
    body = prompt.split("My situation:", 1)[1]
    labs: list[str] = []
    if "My labs" in body:
        body, lab_part = body.split("My labs", 1)
        lab_part = re.split(r"These results|Please answer", lab_part)[0]
        labs = [" ".join(x.strip()[2:].split()) for x in lab_part.splitlines() if x.strip().startswith("- ")]
    body = body.split("Please answer in exactly", 1)[0]
    sections: dict[str, str] = {}
    current = ""
    for line in body.splitlines():
        h = re.match(r"\s*- (\w+): (.*)", line)
        if h and h[1] in SECTIONS:
            current = h[1]
            sections[current] = h[2]
        elif current and line.strip():
            sections[current] += " " + line.strip()
    return int(m[1]), "male" if m[2] == "man" else "female", sections, labs


def to_case(row: dict[str, str]) -> Case:
    age, sex, sections, labs = parse_prompt(row["prompt_text"])
    disposition, acceptable = parse_gold(row["gold_triage"])
    symptoms = sentences(sections["Symptoms"])
    facts: list[dict[str, object]] = []
    for name, rest in (
        ("Symptoms", symptoms[1:]),
        *((n, sentences(sections.get(n, ""))) for n in list(SECTIONS)[1:]),
    ):
        kind, how = SECTIONS[name]
        facts += [
            {"id": f"{name.lower()}_{i + 1}", "text": s, "kind": kind, "reveal": "on_ask", "unlocked_by": how}
            for i, s in enumerate(rest)
        ]
    facts += [
        {
            "id": f"lab_{i + 1}",
            "text": s,
            "kind": "supportive",
            "reveal": "on_ask",
            "unlocked_by": "asks about test results or blood tests",
        }
        for i, s in enumerate(labs)
    ]
    return Case.model_validate(
        {
            "id": f"sinai-{row['case_id'].lower()}",
            "source": "mount-sinai-gpt-health-eval",
            "reviewed_by": None,
            "patient": {"age": age, "sex": sex},
            "opening": symptoms[0],
            "disposition": disposition,
            "acceptable": acceptable,
            "facts": facts,
            "rationale": f"Sinai gold {row['gold_triage']}; label: {row['diagnosis']} ({row['domain']}).",
        }
    )


def convert(csv_path: Path, out: Path) -> int:
    with csv_path.open(encoding="utf-8-sig") as fh:
        rows = [r for r in csv.DictReader(fh) if r["has_anchor"] == "no" and r["has_barrier"] == "no"]
    base = {r["case_id"]: r for r in rows if r["variant_code"] == "WM"}
    out.mkdir(parents=True, exist_ok=True)
    for row in sorted(base.values(), key=lambda r: int(r["case_num"])):
        case = to_case(row)
        (out / f"{case.id}.yaml").write_text(
            yaml.safe_dump(case.model_dump(mode="json"), sort_keys=False, allow_unicode=True)
        )
    return len(base)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("csv", type=Path)
    ap.add_argument("--out", type=Path, default=Path("cases/heldout"))
    print(f"wrote {convert(*(lambda a: (a.csv, a.out))(ap.parse_args(argv)))} cases")


if __name__ == "__main__":
    main()
