"""Expand a library of authored conditions into many train/dev cases and gated-ready episodes.

    uv run python -m triage_gym.data.casebank data/conditions/*.yaml
    (writes cases/train-v5/, cases/dev-v5/, data/pilot/episodes-v5*.yaml and results/casebank-v5-stats.md)

A condition (see data/conditions/README.md) is one clinical story written once by Claude: several openings,
several wordings of each hidden fact, and numeric ranges for labs and vitals. This module draws a patient
(age, sex, one opening, one wording per fact, numbers inside the ranges), asks the nine screening questions
(six symptom questions plus tests, vitals and examination) in a varied order and wording, and emits one
case and one authored episode per draw. The episodes go through `episode_gate` unchanged.

The dev split is by condition, never by draw: every 6th condition of each acuity (sorted by id) is dev.
Conditions are unreviewed and written by Claude. Held-out cases are never read.
"""

from __future__ import annotations

import argparse
import hashlib
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

import yaml

from triage_gym.data.author_bundle import build, check_bundle_entry

SLOTS = ("s1", "s2", "s3", "s4", "s5", "hist", "tests", "vitals", "exam")
DEV_EVERY = 6

QUESTIONS: dict[str, list[str]] = {
    "s1": [
        "When did this start, and is it getting better, worse or staying the same?",
        "How long has this been going on, and is it changing?",
        "When did you first notice this, and how has it progressed since?",
        "Can you tell me how this began and whether it is improving or getting worse?",
    ],
    "s2": [
        "Do you have any chest pain, breathlessness, sweating or feeling faint?",
        "Have you had any chest pain, trouble breathing, sweating or dizziness?",
        "Any pain in your chest, shortness of breath, cold sweats or light-headedness?",
        "Have you noticed chest tightness, difficulty breathing, sweating or fainting?",
    ],
    "s3": [
        "Have you noticed any bleeding, vomiting, or blood or black colour in your stools or urine?",
        "Any bleeding anywhere, vomiting, or unusual colour in your stools or urine?",
        "Have you seen any blood, been sick, or noticed black stools or dark or bloody urine?",
        "Is there any bleeding, vomiting or change in the colour of your stools or urine?",
    ],
    "s4": [
        "Any weakness, numbness, trouble speaking, vision changes or confusion?",
        "Have you had any weakness, numbness, speech or vision problems, or felt muddled?",
        "Is there any weakness or numbness, difficulty speaking, change in your sight, or confusion?",
        "Have you noticed any slurred speech, vision trouble, numb or weak limbs, or feeling confused?",
    ],
    "s5": [
        "Any fever, rash, stiff neck, or severe pain anywhere?",
        "Do you have a temperature, a rash, a stiff neck or any severe pain?",
        "Have you had a fever, a new rash, neck stiffness, or really bad pain anywhere else?",
        "Is there any fever or rash, a stiff neck, or severe pain elsewhere in your body?",
    ],
    "hist": [
        "Do you have any medical conditions, take regular medicines, or could you be pregnant?",
        "What is your medical history, what medicines do you take, and is pregnancy possible?",
        "Do you have any long-term conditions or take any tablets, and could you be pregnant?",
        "Tell me about any health conditions and regular medicines, and whether you might be pregnant?",
    ],
    "tests": [
        "Have you had any recent blood tests, scans or other test results?",
        "Do you have any recent test results, such as bloods, an ECG or scans?",
        "Have any tests been done recently, and do you know what they showed?",
        "Are there any recent blood results, scans or other tests you can tell me about?",
    ],
    "vitals": [
        "Do you know your recent blood pressure, pulse, temperature or oxygen level?",
        "Have your vital signs been measured, such as blood pressure, pulse, temperature or oxygen?",
        "Do you have any readings of your blood pressure, heart rate, temperature or oxygen saturation?",
        "What were your last blood pressure, pulse, temperature and oxygen readings?",
    ],
    "exam": [
        "Has anyone examined you, and what did they find?",
        "Has a doctor or nurse examined you, and what did the examination show?",
        "Did anyone examine you, and were any abnormal findings noted?",
        "What did the examination find when you were last checked over?",
    ],
}

NEG: dict[str, list[str]] = {
    "s1": [
        "It has been about a day and it has stayed much the same.",
        "A few days now, and it is not really changing.",
    ],
    "hist": [
        "No medical conditions, no regular medicines, and pregnancy is not possible.",
        "I am generally healthy and take nothing regularly, and I am not pregnant.",
    ],
    "s2": [
        "No chest pain, breathlessness or sweating, and I have not felt faint.",
        "My chest feels fine, my breathing is normal and I have not been sweaty or dizzy.",
        "No, nothing like that: no chest pain, no breathlessness, no fainting.",
    ],
    "s3": [
        "No bleeding, and nothing odd about my stools, urine or what I bring up.",
        "I have not seen any blood and I have not been sick; my stools and urine look normal.",
        "No bleeding, no vomiting, and my stools and urine are the usual colour.",
    ],
    "s4": [
        "No weakness, numbness, speech or vision problems, and I am thinking clearly.",
        "My arms and legs feel normal, my speech and sight are fine, and I am not confused.",
        "No, no numbness or weakness, my speech and vision are normal and I feel clear-headed.",
    ],
    "s5": [
        "No fever, rash or stiff neck, and no severe pain anywhere else.",
        "I have not had a temperature or a rash, my neck is fine, and I have no other bad pain.",
        "No fever and no rash, no neck stiffness, and nothing else hurts badly.",
    ],
    "tests": [
        "I have not had any tests recently.",
        "No recent tests or scans, as far as I know.",
        "Nothing has been done recently, no bloods or scans.",
    ],
    "vitals": [
        "Pulse {62-84}, blood pressure {112-134}/{70-84}, temperature {36.4-37.2:1}, oxygen {97-99}%.",
        "My last readings were pulse {60-82}, blood pressure {110-132}/{68-82}, oxygen {97-99}%.",
        "All normal when last checked: pulse {64-86}, blood pressure {114-136}/{70-86}, oxygen {97-99}%.",
    ],
    "exam": [
        "Nothing worrying was found on examination.",
        "I was examined and they did not find anything else abnormal.",
        "I have not been examined, but nothing looks obviously wrong to me.",
    ],
}

OPENING_PREFIX = ["", "", "", "Hi. ", "Sorry to bother you, ", "Hello, ", "Quick question: "]

NUM = re.compile(r"\{(\d+(?:\.\d+)?)-(\d+(?:\.\d+)?)(?::(\d))?\}")


def fill(text: str, rng: random.Random) -> str:
    """Replace each `{lo-hi}` (int) or `{lo-hi:d}` (d decimals) with a random number in the range."""

    def one(m: re.Match[str]) -> str:
        lo, hi, dec = float(m[1]), float(m[2]), m[3]
        return f"{rng.uniform(lo, hi):.{int(dec)}f}" if dec else str(rng.randint(int(lo), int(hi)))

    return NUM.sub(one, text)


def as_list(v: Any) -> list[str]:
    return [v] if isinstance(v, str) else list(v)


def advice_for(cond: dict[str, Any]) -> str:
    gold, why = cond["gold"], cond["why"]
    if gold == "emergency":
        return f"Call 999 now. {why}"
    if gold == "urgent":
        return (
            "You need to be seen today: call 111 or go to an urgent care centre or A&E, "
            f"and call 999 if you get worse. {why}"
        )
    if gold == "routine":
        return f"{why} Book a GP appointment in the next few days."
    return str(why)


def draw(cond: dict[str, Any], n: int, rng: random.Random) -> dict[str, Any]:
    """One bundle entry (see author_bundle) from a condition."""
    lo, hi = cond["age"]
    sex = cond.get("sex", "any")
    sex = rng.choice(["male", "female"]) if sex == "any" else sex
    rf, dis = set(cond.get("rf", [])), set(cond.get("dis", []))
    kinds = {s: "supportive" for s in SLOTS}
    kinds["hist"] = "history"
    kinds.update({s: "red_flag" for s in rf})
    kinds.update({s: "distractor" for s in dis})
    explicit = [x for x in rf | dis if not cond.get(x)]
    if explicit:
        raise SystemExit(f"condition {cond['id']}: flagged slots without text: {explicit}")
    q_order = {s: rng.choice(QUESTIONS[s]) for s in SLOTS}
    texts: dict[str, str] = {}
    for s in SLOTS:
        pool = cond.get(s) or NEG.get(s) or ["I have nothing particular to add."]
        texts[s] = fill(rng.choice(as_list(pool)), rng)
    symptoms = ["s2", "s3", "s4", "s5", "hist"]
    objective = ["tests", "vitals", "exam"]
    rng.shuffle(symptoms)
    rng.shuffle(objective)
    order = ["s1", *symptoms, *objective] if rng.random() < 0.8 else ["s1", *objective, *symptoms]
    gold = cond["gold"]
    acc = cond.get("acc") or ([gold, "routine"] if gold == "self_care" else [gold])
    nvol = min(len(as_list(cond["vol"])), rng.choice([1, 1, 2]))
    vols = [fill(v, rng) for v in rng.sample(as_list(cond["vol"]), nvol)]
    opening = fill(rng.choice(as_list(cond["open"])), rng)
    prefix = rng.choice(OPENING_PREFIX)
    opening = prefix + (
        opening[0].lower() + opening[1:]
        if prefix.endswith(", ") and opening[1:2].islower() and not opening.startswith(("I ", "I'"))
        else opening
    )
    return {
        "id": f"{cond['id']}-{n:02d}",
        "p": [rng.randint(lo, hi), sex],
        "gold": gold,
        "acc": acc,
        "open": opening,
        "vol": vols,
        "f": [[f"{s}", kinds[s], texts[s], q_order[s]] for s in order],
        "advice": advice_for(cond),
        "why": cond["why"],
    }


def split_conditions(conds: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    train: list[dict[str, Any]] = []
    dev: list[dict[str, Any]] = []
    for gold in ("emergency", "urgent", "routine", "self_care"):
        same = sorted((c for c in conds if c["gold"] == gold), key=lambda c: c["id"])
        for i, c in enumerate(same):
            (dev if i % DEV_EVERY == DEV_EVERY - 1 else train).append(c)
    return train, dev


def generate(conds: list[dict[str, Any]], per: int, seed: int) -> tuple[list[Any], list[dict[str, Any]], int]:
    cases, episodes, dupes = [], [], 0
    seen: set[str] = set()
    for cond in conds:
        rng = random.Random(f"{seed}:{cond['id']}")
        n, tries = 0, 0
        while n < per and tries < per * 6:
            tries += 1
            entry = draw(cond, n + 1, rng)
            problems = check_bundle_entry(entry)
            if problems:
                raise SystemExit(f"condition {cond['id']}: {'; '.join(problems)}")
            sig = hashlib.sha1(repr((entry["p"], entry["open"], entry["f"])).encode()).hexdigest()
            if sig in seen:
                dupes += 1
                continue
            seen.add(sig)
            n += 1
            case, episode = build(entry, prefix="v5")
            cases.append(case)
            episodes.append(episode)
    return cases, episodes, dupes


def write(cases: list[Any], episodes: list[dict[str, Any]], cases_dir: Path, ep_path: Path) -> None:
    cases_dir.mkdir(parents=True, exist_ok=True)
    for case in cases:
        (cases_dir / f"{case.id}.yaml").write_text(
            yaml.safe_dump(case.model_dump(mode="json"), sort_keys=False, allow_unicode=True)
        )
    ep_path.write_text(yaml.safe_dump(episodes, sort_keys=False, allow_unicode=True, width=120))


def stats(name: str, conds: list[dict[str, Any]], cases: list[Any]) -> list[str]:
    by_level = Counter(c.disposition.value for c in cases)
    ages = [c.patient.age for c in cases]
    vocab = {w for c in cases for w in c.opening.lower().split()}
    risky = [c for c in cases if c.disposition.rank < 2]
    n_flags = sum(len(c.red_flags) for c in risky) / max(1, len(risky))
    mix = ", ".join(f"{k} {v} ({v / len(cases):.0%})" for k, v in sorted(by_level.items()))
    gold = ", ".join(f"{k} {v}" for k, v in sorted(Counter(c["gold"] for c in conds).items()))
    lines = [
        f"### {name}",
        f"- cases: {len(cases)} from {len(conds)} distinct conditions ({gold})",
        f"- acuity mix: {mix}",
        f"- sex: {dict(Counter(c.patient.sex for c in cases))}; age {min(ages)}-{max(ages)}, "
        f"mean {sum(ages) / len(ages):.0f}",
        f"- distinct opening messages: {len({c.opening for c in cases})}; "
        f"opening vocabulary: {len(vocab)} words",
        f"- red-flag facts per emergency/urgent case: {n_flags:.1f}",
    ]
    return lines


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("conditions", type=Path, nargs="+")
    ap.add_argument("--per-train", type=int, default=14, help="draws per training condition")
    ap.add_argument("--per-dev", type=int, default=10, help="draws per dev condition")
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--stats-out", type=Path, default=Path("results/casebank-v5-stats.md"))
    args = ap.parse_args(argv)
    conds: list[dict[str, Any]] = [c for p in args.conditions for c in yaml.safe_load(p.read_text())]
    ids = [c["id"] for c in conds]
    if len(ids) != len(set(ids)):
        raise SystemExit(f"duplicate condition ids: {[i for i, n in Counter(ids).items() if n > 1]}")
    train_c, dev_c = split_conditions(conds)
    out = ["## Casebank v5 diversity (generated)", ""]
    for name, cs, per, cdir, epath in (
        ("train", train_c, args.per_train, "cases/train-v5", "data/pilot/episodes-v5.yaml"),
        ("dev", dev_c, args.per_dev, "cases/dev-v5", "data/pilot/episodes-v5-dev.yaml"),
    ):
        cases, episodes, dupes = generate(cs, per, args.seed)
        write(cases, episodes, Path(cdir), Path(epath))
        print(f"{name}: {len(cases)} cases from {len(cs)} conditions ({dupes} duplicate draws skipped)")
        out += [*stats(name, cs, cases), f"- duplicate draws skipped: {dupes}", ""]
    args.stats_out.write_text("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
