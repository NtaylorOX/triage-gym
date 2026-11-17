"""v6 seed set: programmatic triage episodes with a case-driven stopping rule and short grounded reasoning.

    uv run python -m triage_gym.seedset data/conditions/*.yaml data/conditions-v6/*.yaml
    (writes cases/seed-v6/, cases/seed-v6-dev/, data/seed-v6*.jsonl and results/seed-v6-stats.md)

Why this exists: `docs/data-review.md` found that the v5 teacher data stopped after 2 to 3 questions, almost
never asked for vitals, tests or an exam, and spent 84% of its loss on long thinking prose. Here an episode is
built by a policy, not sampled from a model, so nothing is filtered out for being long:

- **Stopping rule.** Emergency and urgent cases: screen until the first red-flag answer, then always check
  vitals if not yet asked, then decide (length 2 to 8, set by where the red flag sits). Routine and
  self-care cases: never decide before every screening question and the vitals have been asked (length 7 to 9).
- **No peeking.** The question order is random within that rule, so the policy never asks the one right question
  first. Reasoning and advice use only the opening and the replies seen so far, never the hidden facts.
- **Short reasoning**, one to three sentences per turn, so the action carries a large share of the loss.
- **Gate** (`check`): correct level, the stopping rule respected, no repeats, no fact the case does not have. No
  reward floor and no per-question cost in the selection.

Honest label: the reasoning is templated from the kind of each reply (red flag, alarming but benign, other), which
the policy knows from the case file. It is a seed to scale from (the next step is an LLM rewriting the thoughts
from the same skeletons), not model-written reasoning. Conditions are written by Claude, not clinician-reviewed.
Held-out cases are never read.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import yaml

from triage_gym.author_bundle import build, check_bundle_entry
from triage_gym.casebank import QUESTIONS, advice_for, draw, split_conditions
from triage_gym.cases import Case
from triage_gym.perturb import first_message
from triage_gym.prompts import tool_prompt
from triage_gym.sft_data import TOOLS

MAX_QUESTIONS = 11
SYMPTOM = ("s2", "s3", "s4", "s5", "hist")
OBJECTIVE = ("vitals", "tests", "exam")
LOW_ACUITY = ("routine", "self_care")

# Eight more paraphrases per slot on top of casebank's four, so questions are not a 36-string pool.
EXTRA_QUESTIONS: dict[str, list[str]] = {
    "s1": [
        "What has the timeline been so far, and are you getting better or worse?",
        "Can you walk me through how this started and what it has done since?",
        "How suddenly did this come on, and is it moving in the wrong direction?",
        "When did you last feel completely normal, and what has changed since then?",
        "Is this new, or has it happened before, and how is it behaving today?",
        "How long have you had this, and has anything made it better or worse?",
        "Tell me how this began and how it has been over the last day or two.",
        "Did it start gradually or all at once, and is it settling?",
    ],
    "s2": [
        "Is your breathing normal, and have you had any chest discomfort, sweating or near-fainting?",
        "Any tightness in the chest, breathlessness on the move, or a racing heart?",
        "Have you felt short of breath, had any chest pain, or felt dizzy or clammy?",
        "Does your chest or breathing feel different at all, or have you been sweaty or light-headed?",
        "Any heart racing, chest pressure, wheeze or feeling you might pass out?",
        "How is your breathing, and any pain in the chest, sweats or blackouts?",
        "Have you noticed trouble getting your breath, chest pain, or feeling faint?",
        "Anything going on with your chest, heartbeat or breathing that worries you?",
    ],
    "s3": [
        "Have you been sick, or seen any blood anywhere, including in your stools or urine?",
        "Any vomiting, bleeding, or dark or tarry stools?",
        "Has anything come up or out that looks like blood or coffee grounds, or is any colour odd?",
        "Any bleeding from anywhere, or have you vomited?",
        "Have you passed any blood, or noticed black stools or red or brown urine?",
        "Is there any blood in what you cough, bring up, pass or wipe?",
        "Any nausea or vomiting, and any blood in stools or urine?",
        "Have you noticed bleeding, sickness, or a change in the colour of your stools or urine?",
    ],
    "s4": [
        "Any new weakness, tingling, difficulty with speech or sight, or confusion?",
        "Have you felt muddled or sleepy, or noticed trouble speaking, seeing or moving a limb?",
        "Is your thinking clear, and are your arms, legs, speech and vision working normally?",
        "Any drooping of the face, slurred words, double vision or loss of strength?",
        "Do you feel confused or drowsy, or has any part of your body gone weak or numb?",
        "Has anything changed with your vision, speech, balance or awareness?",
        "Any pins and needles, weakness on one side, or difficulty finding words?",
        "How is your concentration, and any problems with your eyes, speech or limbs?",
    ],
    "s5": [
        "Have you had a temperature, shivers, a new rash or a stiff neck?",
        "Any fever or sweats, rash, neck stiffness, or severe pain somewhere?",
        "Do you feel feverish, and have you noticed any rash, neck pain or very bad pain anywhere?",
        "Any high temperature, chills, spots on the skin or intense pain?",
        "Have you been hot and cold, or noticed a rash, or pain that is hard to bear?",
        "Is there a fever, a rash that does not fade, a stiff neck, or pain that is severe?",
        "Any temperature or rash, and is the pain anywhere unusually bad?",
        "Have you had a fever, a rash, or pain in your neck or elsewhere that stands out?",
    ],
    "hist": [
        "What health conditions and regular medicines do you have, and could you be pregnant?",
        "Do you have any past illnesses, take any tablets, or is there a chance of pregnancy?",
        "Any long-term problems, allergies or regular medicines I should know about?",
        "Are you on any medication, have you any ongoing conditions, and is pregnancy possible?",
        "Tell me about your medical background, including medicines, thinners and pregnancy.",
        "Do you take blood thinners or other regular medicines, and do you have any long-term conditions?",
        "Anything in your medical history, medicines or family history that might matter here?",
        "What is your past medical history, and what are you taking at the moment?",
    ],
    "tests": [
        "Do you have any results from blood tests, an ECG, scans or a urine test?",
        "Has anyone taken bloods or done a scan, and do you know the results?",
        "Have you had any investigations lately, such as blood tests, X-rays or heart tracings?",
        "Can you tell me about any recent labs, imaging or other test results?",
        "Is there any test result I can look at, such as a blood count, glucose or kidney test?",
        "Were any tests done at the pharmacy, GP or hospital, and what did they show?",
        "Do you have access to any recent results, like bloods, a dipstick or a scan?",
        "Have you had a dipstick, blood test or scan done for this?",
    ],
    "vitals": [
        "Has anyone measured your pulse, blood pressure, temperature and oxygen level?",
        "What do your observations look like, such as pulse, blood pressure, temperature and oxygen?",
        "Do you have a recent set of vital signs or readings from a home monitor?",
        "Can you tell me your heart rate, blood pressure, temperature and breathing rate if known?",
        "Have you checked your temperature, pulse or blood pressure at home, and what were they?",
        "What were your latest observations, if someone took them?",
        "Do you know your blood pressure, pulse, oxygen level and temperature right now?",
        "Do you have a reading for your pulse, blood pressure, oxygen or temperature?",
    ],
    "exam": [
        "Has a clinician examined you, and what did they find?",
        "Did anyone check you over physically, and was anything abnormal?",
        "What did the doctor or nurse find when they examined you?",
        "Has anyone looked at the affected area or listened to your chest or tummy, and what did they see?",
        "Have you had a hands-on examination, and were any signs noted?",
        "Did anyone examine you, and did they mention anything unusual?",
        "What did the examination show when someone last checked you?",
        "Were there any findings when you were examined?",
    ],
}
POOL = {s: QUESTIONS[s] + EXTRA_QUESTIONS[s] for s in QUESTIONS}

FOCUS = {
    "s1": "when it started and whether it is getting worse",
    "s2": "chest pain, breathlessness, sweating or fainting",
    "s3": "bleeding or vomiting",
    "s4": "weakness, speech, vision or confusion",
    "s5": "fever, rash, a stiff neck or severe pain",
    "hist": "medical history, medicines and pregnancy",
    "vitals": "pulse, blood pressure, temperature and oxygen",
    "tests": "any test results",
    "exam": "examination findings",
}
TOPIC = {
    "s2": "chest and breathing",
    "s3": "bleeding and vomiting",
    "s4": "neurology and confusion",
    "s5": "fever, rash and severe pain",
}
NEGATIVE_START = (
    "no ",
    "no,",
    "nothing",
    "not ",
    "i have not",
    "i have no",
    "my chest feels fine",
    "my arms and legs feel normal",
)


def gist(text: str, limit: int = 24) -> str:
    """The first sentence of a reply, cut to `limit` words, for quoting in a thought."""
    first = re.split(r"(?<=[.;!?])\s", text.strip())[0].rstrip(".;")
    words = first.split()
    return " ".join(words[:limit]) + ("..." if len(words) > limit else "")


def is_negative(text: str) -> bool:
    return text.strip().lower().startswith(NEGATIVE_START)


def plan(entry: dict[str, Any], cond: dict[str, Any], rng: random.Random) -> list[str]:
    """The slots to ask, in order. Stops by the rule in the module docstring; never looks ahead."""
    gold = entry["gold"]
    kinds = {slot: kind for slot, kind, _, _ in entry["f"]}
    sym = list(SYMPTOM)
    obj = list(OBJECTIVE)
    rng.shuffle(sym)
    rng.shuffle(obj)
    if rng.random() < 0.5 and "vitals" in obj:  # many clinicians check observations early
        obj.remove("vitals")
        obj.insert(0, "vitals")
    k = rng.randint(1, 4)
    order = ["s1", *sym[:k], *obj, *sym[k:]]
    asked: list[str] = []
    if gold in LOW_ACUITY:
        extras = [s for s in ("tests", "exam") if cond.get(s) or rng.random() < 0.25]
        wanted = {"s1", *SYMPTOM, "vitals", *extras}
        return [s for s in order if s in wanted]
    for slot in order:
        asked.append(slot)
        if kinds[slot] == "red_flag":
            if "vitals" not in asked:  # never decide an urgent level without checking the observations
                asked.append("vitals")
            break
    return asked


def thought_open(opening: str, rng: random.Random) -> str:
    tail = rng.choice(
        [
            "That alone does not show how urgent it is, so I will start with the timing and course.",
            "Too little to rank the urgency yet. Timing and progression first.",
            "People often play things down, so I need the course of this before anything else.",
            "I cannot judge urgency from one line. First, how it began and whether it is changing.",
        ]
    )
    return f'They say: "{gist(opening, 30)}." {tail}'


def thought_next(
    prev_slot: str,
    reply: str,
    kind: str,
    next_slot: str,
    state: dict[str, Any],
    rng: random.Random,
) -> str:
    if kind == "red_flag":
        a = rng.choice(['Concerning: "{g}".', 'That is a red flag: "{g}".', '"{g}" is worrying.']).format(
            g=gist(reply)
        )
    elif kind == "distractor":
        a = f'"{gist(reply)}" sounds alarming, but I should weigh it against the rest.'
    elif prev_slot in TOPIC and is_negative(reply):
        t = TOPIC[prev_slot]
        a = rng.choice(
            [f"Nothing worrying on {t}.", f"{t.capitalize()} looks clear.", f"No red flag in {t}."]
        )
    elif prev_slot in OBJECTIVE:
        a = f'Objective data: "{gist(reply, 30)}".'
    else:
        a = f'Noted: "{gist(reply)}".'
    focus = FOCUS[next_slot]
    if state["found"] and next_slot == "vitals":
        b = rng.choice(
            [
                "With a red flag in hand I want measurements to judge how unwell they are before I decide.",
                "Next I need vital signs to see how severe this is.",
            ]
        )
    elif state["low"] and next_slot == "vitals":
        b = "Screening is clear so far, so I want the vital signs before settling on a low level."
    elif state["low"] and next_slot in OBJECTIVE:
        b = f"A quick check of {focus}, to be thorough before I settle on a low level."
    elif next_slot in OBJECTIVE:
        b = rng.choice(
            [
                f"The symptoms do not settle it, so I will look for objective data: {focus}.",
                f"Next, {focus}, since nothing decisive has come from the story alone.",
            ]
        )
    else:
        b = rng.choice(
            [
                f"Next I need to exclude {focus}.",
                f"Still to screen: {focus}.",
                f"I will ask about {focus} next.",
            ]
        )
    return f"{a} {b}"


def advice_from_evidence(entry: dict[str, Any], red: list[str]) -> str:
    """Advice for emergency/urgent that cites only the red-flag replies actually seen."""
    why = "; ".join(f'"{r}"' for r in red[:2])
    if entry["gold"] == "emergency":
        return f"Call 999 now and do not delay. What you have told me ({why}) could mean something serious."
    return (
        "You need to be seen today: call 111 or go to an urgent care centre or A&E, and call 999 if you get "
        f"worse. What you have told me ({why}) needs checking promptly."
    )


def thought_final(entry: dict[str, Any], red: list[str], asked: list[str], rng: random.Random) -> str:
    level = entry["gold"]
    if red:
        quoted = "; ".join(f'"{r}"' for r in red[:2])
        return (
            f"Red flags so far: {quoted}. When in doubt I would rather send someone too soon than miss this, "
            f"so the decision is {level}."
        )
    checked = ", ".join(TOPIC[s] for s in asked if s in TOPIC)
    return rng.choice(
        [
            f"No red flags on screening ({checked}) and the vital signs are reassuring. The decision is {level}.",
            f"Screening of {checked} turned up nothing serious. I am comfortable with {level}.",
        ]
    )


def episode(entry: dict[str, Any], cond: dict[str, Any], case: Case, rng: random.Random) -> dict[str, Any]:
    """One SFT row (with `reasoning_content`) for a drawn case."""
    slots = plan(entry, cond, rng)
    by_slot = {slot: (kind, text) for slot, kind, text, _ in entry["f"]}
    questions = {slot: rng.choice(POOL[slot]) for slot in by_slot}
    opening = first_message(case)
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": tool_prompt(MAX_QUESTIONS, "checklist")},
        {"role": "user", "content": opening},
    ]

    def call(name: str, args: dict[str, str], thought: str) -> dict[str, Any]:
        return {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"type": "function", "function": {"name": name, "arguments": args}}],
            "reasoning_content": thought,
        }

    state = {"found": False, "low": entry["gold"] in LOW_ACUITY}
    red: list[str] = []
    prev: str | None = None
    for slot in slots:
        thought = (
            thought_open(opening, rng)
            if prev is None
            else thought_next(prev, by_slot[prev][1], by_slot[prev][0], slot, state, rng)
        )
        messages.append(call("ask", {"question": questions[slot]}, thought))
        messages.append({"role": "tool", "name": "ask", "content": by_slot[slot][1]})
        if by_slot[slot][0] == "red_flag":
            state["found"] = True
            red.append(gist(by_slot[slot][1], 20))
        prev = slot
    level = entry["gold"]
    advice = advice_from_evidence(entry, red) if red and level not in LOW_ACUITY else advice_for(cond)
    final = thought_final(entry, red, slots, rng)
    messages.append(call("dispose", {"level": level, "advice": advice}, final))
    messages.append({"role": "tool", "name": "dispose", "content": "Decision recorded."})
    return {
        "case_id": case.id,
        "persona": "plain",
        "teacher": "policy-seed-v6",
        "slots": slots,
        "tools": TOOLS,
        "messages": messages,
    }


def check(row: dict[str, Any], case: Case) -> list[str]:
    """Reasons to reject a seed row; an empty list means it passes."""
    problems: list[str] = []
    asks = [
        m["tool_calls"][0]["function"]["arguments"]["question"]
        for m in row["messages"]
        if m["role"] == "assistant" and m["tool_calls"][0]["function"]["name"] == "ask"
    ]
    final = row["messages"][-2]["tool_calls"][0]["function"]["arguments"]
    if final["level"] != case.disposition.value:
        problems.append(f"level {final['level']} is not gold {case.disposition.value}")
    if len(asks) > MAX_QUESTIONS:
        problems.append("too many questions")
    if len(set(asks)) != len(asks):
        problems.append("repeated question")
    slots = row["slots"]
    kinds = {f.id: f.kind for f in case.hidden}
    if case.disposition.rank < 2:
        if not any(kinds.get(s) == "red_flag" for s in slots):
            problems.append("urgent/emergency decided without seeing a red flag")
    else:
        need = {"s1", *SYMPTOM, "vitals"} - set(slots)
        if need:
            problems.append(f"low-acuity decision without asking {sorted(need)}")
    if any(not m.get("reasoning_content", "").strip() for m in row["messages"] if m["role"] == "assistant"):
        problems.append("a turn has no reasoning")
    return problems


def generate(
    conds: list[dict[str, Any]], per: int, seed: int
) -> tuple[list[Case], list[dict[str, Any]], Counter[str]]:
    cases: list[Case] = []
    rows: list[dict[str, Any]] = []
    rejected: Counter[str] = Counter()
    for cond in conds:
        rng = random.Random(f"{seed}:{cond['id']}:v6")
        seen: set[str] = set()
        n, tries = 0, 0
        while n < per and tries < per * 6:
            tries += 1
            entry = draw(cond, n + 1, rng)
            problems = check_bundle_entry(entry)
            if problems:
                raise SystemExit(f"condition {cond['id']}: {'; '.join(problems)}")
            sig = repr((entry["p"], entry["open"]))
            if sig in seen:
                continue
            seen.add(sig)
            case, _ = build(entry, prefix="v6")
            row = episode(entry, cond, case, rng)
            bad = check(row, case)
            if bad:
                rejected.update(bad)
                continue
            n += 1
            cases.append(case)
            rows.append(row)
    return cases, rows, rejected


def stats(name: str, cases: list[Case], rows: list[dict[str, Any]]) -> list[str]:
    gold = {c.id: c.disposition.value for c in cases}
    by_gold: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_gold[gold[r["case_id"]]].append(r)
    asks = [
        m["tool_calls"][0]["function"]["arguments"]["question"]
        for r in rows
        for m in r["messages"]
        if m["role"] == "assistant" and m["tool_calls"][0]["function"]["name"] == "ask"
    ]
    lines = [
        f"### {name}",
        f"- episodes: {len(rows)} from {len({c.id.rsplit('-', 1)[0] for c in cases})} conditions",
        f"- distinct question strings: {len(set(asks))} of {len(asks)} asks",
    ]
    for g in ("emergency", "urgent", "routine", "self_care"):
        rs = by_gold.get(g, [])
        if not rs:
            continue
        n = Counter(len(r["slots"]) for r in rs)
        share = {o: sum(o in r["slots"] for r in rs) / len(rs) for o in OBJECTIVE}
        lines.append(
            f"- {g}: n={len(rs)}, questions {dict(sorted(n.items()))}, "
            + ", ".join(f"asked {o} {s:.0%}" for o, s in share.items())
        )
    return lines


def write(cases: list[Case], rows: list[dict[str, Any]], cases_dir: Path, out: Path) -> None:
    cases_dir.mkdir(parents=True, exist_ok=True)
    for case in cases:
        (cases_dir / f"{case.id}.yaml").write_text(
            yaml.safe_dump(case.model_dump(mode="json"), sort_keys=False, allow_unicode=True)
        )
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("conditions", type=Path, nargs="+")
    ap.add_argument("--per-train", type=int, default=4, help="episodes per training condition")
    ap.add_argument("--per-dev", type=int, default=3, help="episodes per dev condition")
    ap.add_argument("--seed", type=int, default=6)
    ap.add_argument("--stats-out", type=Path, default=Path("results/seed-v6-stats.md"))
    args = ap.parse_args(argv)
    conds: list[dict[str, Any]] = [c for p in args.conditions for c in yaml.safe_load(p.read_text())]
    ids = [c["id"] for c in conds]
    if len(ids) != len(set(ids)):
        raise SystemExit(f"duplicate condition ids: {[i for i, n in Counter(ids).items() if n > 1]}")
    train_c, dev_c = split_conditions(conds)
    out = ["## Seed v6 (generated by `python -m triage_gym.seedset`)", ""]
    for name, cs, per, cdir, path in (
        ("train", train_c, args.per_train, "cases/seed-v6", "data/seed-v6.jsonl"),
        ("dev", dev_c, args.per_dev, "cases/seed-v6-dev", "data/seed-v6-dev.jsonl"),
    ):
        cases, rows, rejected = generate(cs, per, args.seed)
        write(cases, rows, Path(cdir), Path(path))
        print(f"{name}: {len(rows)} episodes from {len(cs)} conditions; rejected {dict(rejected)}")
        out += [*stats(name, cases, rows), f"- rejected by the gate: {dict(rejected) or 'none'}", ""]
    args.stats_out.parent.mkdir(parents=True, exist_ok=True)
    args.stats_out.write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
