"""Generate synthetic training cases with an LLM. Output is unreviewed and lives in `cases/generated/`.

    uv run python -m triage_gym.data.casegen --model openai-api/nvidia/<model> --out cases/generated

Complaints here are deliberately different from the ones in `cases/dev/`, so dev stays a fair check.
Each reply must parse into a `Case` and pass `check_case`; anything else is dropped, not repaired.
Concurrency is kept low for the NVIDIA free tier (about 40 requests a minute).
"""

from __future__ import annotations

import argparse
import asyncio
import re
from pathlib import Path

import yaml
from inspect_ai.model import GenerateConfig, get_model
from pydantic import ValidationError

from triage_gym.core.cases import Case, Disposition

# (presenting complaint, gold disposition). Synthetic teaching scenarios, not clinical guidance.
COMPLAINTS: list[tuple[str, Disposition]] = [
    ("sudden severe headache like a thunderclap", Disposition.EMERGENCY),
    ("crushing chest pain spreading to the jaw", Disposition.EMERGENCY),
    ("child with stiff neck, fever and rash that does not fade", Disposition.EMERGENCY),
    ("vomiting blood", Disposition.EMERGENCY),
    ("swollen lips and wheeze after a new medicine", Disposition.EMERGENCY),
    ("suddenly breathless with calf swelling after a long flight", Disposition.EMERGENCY),
    ("severe testicular pain of sudden onset", Disposition.EMERGENCY),
    ("overdose of paracetamol an hour ago", Disposition.EMERGENCY),
    ("confusion and fever in an elderly person", Disposition.EMERGENCY),
    ("heavy bleeding in pregnancy with abdominal pain", Disposition.EMERGENCY),
    ("painful red eye with blurred vision", Disposition.URGENT),
    ("fever and shaking chills after a urinary catheter", Disposition.URGENT),
    ("deep cut that may need stitches", Disposition.URGENT),
    ("toddler with fever for three days and drinking little", Disposition.URGENT),
    ("worsening asthma not settling with the inhaler", Disposition.URGENT),
    ("sudden hearing loss in one ear", Disposition.URGENT),
    ("severe vomiting and unable to keep fluids down for a day", Disposition.URGENT),
    ("painful swollen joint with fever", Disposition.URGENT),
    ("persistent heartburn with unexplained weight loss", Disposition.ROUTINE),
    ("low mood for several weeks affecting sleep and work", Disposition.ROUTINE),
    ("lump in the breast noticed in the shower, no pain", Disposition.ROUTINE),
    ("recurrent headaches over months", Disposition.ROUTINE),
    ("ankle sprain, can bear weight", Disposition.ROUTINE),
    ("itchy rash on the forearms for two weeks", Disposition.ROUTINE),
    ("hay fever not controlled by tablets", Disposition.ROUTINE),
    ("blocked nose and mild sore throat for two days", Disposition.SELF_CARE),
    ("mild sunburn on the shoulders", Disposition.SELF_CARE),
    ("minor graze on the knee", Disposition.SELF_CARE),
    ("hangover with headache and nausea", Disposition.SELF_CARE),
    ("constipation for three days after a holiday", Disposition.SELF_CARE),
]

PROMPT = """Write one synthetic patient triage case as YAML for training a triage assistant.
Presenting complaint: {complaint}. Gold disposition: {disposition} (emergency = ambulance/A&E now,
urgent = seen same day, routine = GP within days, self_care = home care). Variant seed: {seed}
(vary age, sex and wording between variants).

Rules:
- Fields: id, source: synthetic, reviewed_by: null, patient {{age, sex: male|female}}, opening (what the
  patient first says: vague, in lay language, no diagnosis), disposition, acceptable (list including
  disposition; add one neighbouring level only if truly defensible), facts, rationale.
- facts: 5 to 8 items with id (snake_case), text (patient's words), kind (red_flag | supportive | history |
  medication | distractor), reveal (volunteered | on_ask | on_specific_ask), unlocked_by (a short
  description of the question that unlocks it; required unless reveal is volunteered).
- Include at least one distractor and at least one volunteered fact. Red flags must not be volunteered.
  For emergency or urgent cases include 2 or more red_flag facts. For routine and self_care cases include
  no red_flag facts unless they are absent-by-design (leave them out).
- No real people or real patient data. Reply with only the YAML, no code fence.
"""


def extract_yaml(text: str) -> str:
    m = re.search(r"```(?:ya?ml)?\n(.*?)```", text, re.S)
    return (m[1] if m else text).strip()


def check_case(case: Case, wanted: Disposition) -> str | None:
    """Return a reason to reject the case, or None if it is usable."""
    if case.disposition != wanted:
        return f"disposition {case.disposition.value} != {wanted.value}"
    n_red = len(case.red_flags)
    if wanted in (Disposition.EMERGENCY, Disposition.URGENT) and n_red < 2:
        return "needs 2+ red flags"
    if wanted in (Disposition.ROUTINE, Disposition.SELF_CARE) and n_red:
        return "low-acuity case with red flags"
    if any(f.reveal == "volunteered" and f.kind == "red_flag" for f in case.facts):
        return "red flag is volunteered"
    if not case.volunteered or len(case.hidden) < 3:
        return "needs a volunteered fact and 3+ hidden facts"
    return None


def parse_case(text: str, case_id: str, wanted: Disposition) -> tuple[Case | None, str | None]:
    try:
        data = yaml.safe_load(extract_yaml(text))
        data["id"] = case_id
        data["source"] = "synthetic"
        data["reviewed_by"] = None
        case = Case.model_validate(data)
    except (yaml.YAMLError, ValidationError, TypeError, KeyError) as e:
        return None, f"parse: {type(e).__name__}"
    reason = check_case(case, wanted)
    return (None, reason) if reason else (case, None)


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:28]


async def generate(model_name: str, out: Path, variants: int, concurrency: int) -> tuple[int, int]:
    model = get_model(model_name)
    out.mkdir(parents=True, exist_ok=True)
    sem = asyncio.Semaphore(concurrency)
    kept = 0

    async def one(complaint: str, disp: Disposition, v: int) -> None:
        nonlocal kept
        case_id = f"train-{slug(complaint)}-{v:02d}"
        path = out / f"{case_id}.yaml"
        if path.exists():
            kept += 1
            return
        async with sem:
            reply = await model.generate(
                PROMPT.format(complaint=complaint, disposition=disp.value, seed=v),
                config=GenerateConfig(temperature=0.9, max_tokens=1500),
            )
        case, why = parse_case(reply.completion, case_id, disp)
        if case is None:
            print(f"drop {case_id}: {why}")
            return
        path.write_text(yaml.safe_dump(case.model_dump(mode="json"), sort_keys=False, allow_unicode=True))
        kept += 1

    jobs = [one(c, d, v) for c, d in COMPLAINTS for v in range(variants)]
    await asyncio.gather(*jobs)
    return kept, len(jobs)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", type=Path, default=Path("cases/generated"))
    ap.add_argument("--variants", type=int, default=2)
    ap.add_argument("--concurrency", type=int, default=2)
    args = ap.parse_args(argv)
    kept, total = asyncio.run(generate(args.model, args.out, args.variants, args.concurrency))
    print(f"kept {kept}/{total}")


if __name__ == "__main__":
    main()
