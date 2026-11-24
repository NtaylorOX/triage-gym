"""v6 seed set: programmatic triage episodes with a case-driven stopping rule and short grounded reasoning.

    uv run python -m triage_gym.data.seedset data/conditions/*.yaml data/conditions-v6/*.yaml
    (writes cases/seed-v6/, cases/seed-v6-dev/, data/seed-v6*.jsonl and results/seed-v6-stats.md)

Why this exists: `docs/data-review.md` found that the v5 teacher data stopped after 2 to 3 questions, almost
never asked for vitals, tests or an exam, and spent 84% of its loss on long thinking prose. Here an episode is
built by a policy, not sampled from a model, so nothing is filtered out for being long:

- **Stopping rule.** Emergency and urgent cases: screen until the first red-flag answer, then always check
  vitals if not yet asked, then decide (2 to 8 questions, by where the red flag sits). Routine and
  self-care cases: never decide before every screening question and the vitals are asked (7 to 9).
- **No peeking.** The order is random within that rule, so the policy never asks the one right question first.
  Reasoning and advice use only the opening and the replies seen so far, never the hidden facts.
- **Short reasoning**, one to three sentences per turn, so the action carries a large share of the loss.
- **Gate** (`check`): correct level, the stopping rule respected, no repeats, no fact the case does not have.
  No reward floor and no per-question cost in the selection.

Honest label: the reasoning is templated from the kind of each reply (red flag, alarming but benign, other),
which the policy knows from the case file. It is a seed to scale from (the next step is an LLM rewriting the
thoughts from the same skeletons), not model-written reasoning. Conditions are written by Claude, not
clinician-reviewed. Held-out cases are never read.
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

from triage_gym.core.cases import Case
from triage_gym.core.perturb import first_message
from triage_gym.core.prompts import tool_prompt
from triage_gym.data.author_bundle import build, check_bundle_entry
from triage_gym.data.casebank import (
    NEG,
    OPENING_PREFIX,
    QUESTIONS,
    advice_for,
    as_list,
    fill,
    split_conditions,
)
from triage_gym.data.sft_data import TOOLS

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
MH_QUESTIONS: dict[str, list[str]] = {
    "mood": [
        "How has your mood been lately, and how are you sleeping, eating and enjoying things?",
        "Can you tell me how you have been feeling in yourself, including sleep and appetite?",
        "Have you been feeling low or anxious, and has it affected your sleep, eating or interest in things?",
        "How would you describe your mood over the last few weeks?",
        "What has your mood, energy and sleep been like?",
        "Are you still enjoying the things you usually like, and how are you sleeping?",
        "How have you been coping emotionally, and how is your appetite and sleep?",
        "Tell me about your mood and how you have been managing day to day.",
    ],
    "si": [
        "Have you had any thoughts of harming yourself or of ending your life?",
        "Do you ever think about hurting yourself, or that you would be better off dead?",
        "Have things ever got so bad that you thought about suicide or self-harm?",
        "Are you having any thoughts about not wanting to be here or about hurting yourself?",
        "I have to ask directly: have you had thoughts of killing yourself or harming yourself?",
        "Has the thought of ending your life or hurting yourself crossed your mind?",
        "Are you safe right now, and have you had thoughts of self-harm or suicide?",
        "Do you have any thoughts of suicide or of hurting yourself in any way?",
    ],
    "plan": [
        "Have you thought about how you might do it, and do you have the means to hand?",
        "Do you have a plan, and do you intend to act on it, now or soon?",
        "Have you made any plans or got anything ready, and how close do you feel to acting?",
        "Have you thought about how or when, and is there anything with you that you could use?",
        "Is there a particular method in mind, and do you think you might act on it?",
        "Do you have any plan or intention to act, and what is within reach right now?",
        "How strong is the urge to act, and have you decided how?",
        "Are you planning to do anything, and have you got what you would need?",
    ],
    "psych": [
        "Have you heard or seen anything others do not, or felt that people are against you?",
        "Do you ever hear voices, see things, or feel people are watching or talking about you?",
        "Have you noticed strange experiences, like voices, visions or beliefs others find odd?",
        "Is your thinking clear, and have you heard or seen things that are not there?",
        "Do you feel confused or suspicious of people, or hear voices when you are alone?",
        "Has anything felt unreal, or have you heard voices telling you things?",
        "Are you troubled by voices, odd beliefs or a sense of being followed?",
        "Do you know where you are and what day it is, and are you seeing or hearing anything unusual?",
    ],
    "subst": [
        "How much alcohol do you drink, and do you use any drugs or take anything else?",
        "Have you been drinking or using drugs, and when did you last?",
        "Tell me about alcohol, cannabis or any other substances or medicines you are taking.",
        "What do you drink or take in a typical day, and when was the last time?",
        "Have you used alcohol, drugs or taken any extra tablets recently?",
        "Do you drink or use anything to cope, and have you stopped suddenly recently?",
        "Any alcohol, recreational drugs or unusual medicines in the last day or two?",
        "How much have you had to drink or take today and over the past week?",
    ],
}
SYMPTOM_SLOTS_MH = tuple(MH_QUESTIONS)
POOL = {
    **{s: QUESTIONS[s] + EXTRA_QUESTIONS[s] for s in QUESTIONS},
    **MH_QUESTIONS,
}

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
    "mood": "mood, sleep and appetite",
    "si": "thoughts of suicide or self-harm",
    "plan": "any plan, means and intent",
    "psych": "voices, paranoia or confusion",
    "subst": "alcohol, drugs and medicines",
}
TOPIC = {
    "mood": "mood and sleep",
    "si": "thoughts of self-harm",
    "plan": "plan and means",
    "psych": "voices and paranoia",
    "subst": "alcohol and drugs",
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


def draw_v6(cond: dict[str, Any], n: int, rng: random.Random) -> dict[str, Any]:
    """One bundle entry for `author_bundle.build`.

    Medical conditions get all nine slots (negative text where the condition has none). `mh: true` conditions
    get only the slots they author, because most medical screens make no sense for them."""
    lo, hi = cond["age"]
    sex = cond.get("sex", "any")
    sex = rng.choice(["male", "female"]) if sex == "any" else sex
    rf, dis = set(cond.get("rf", [])), set(cond.get("dis", []))
    mh = bool(cond.get("mh"))
    candidates = ("s1", "s2", "s3", "s4", "s5", "hist", "tests", "vitals", "exam", *SYMPTOM_SLOTS_MH)
    slots = [
        s for s in candidates if (cond.get(s) if mh else (s in QUESTIONS and (cond.get(s) or NEG.get(s))))
    ]
    if not mh:
        slots += [s for s in SYMPTOM_SLOTS_MH if cond.get(s)]
    explicit = [x for x in rf | dis if not cond.get(x)]
    if explicit:
        raise SystemExit(f"condition {cond['id']}: flagged slots without text: {explicit}")
    texts = {s: fill(rng.choice(as_list(cond.get(s) or NEG[s])), rng) for s in slots}
    order = list(slots)
    rng.shuffle(order)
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
    kinds = {s: "red_flag" if s in rf else "distractor" if s in dis else "supportive" for s in slots}
    if kinds.get("hist") == "supportive":
        kinds["hist"] = "history"
    advice = cond["why"] if mh else advice_for(cond)
    return {
        "id": f"{cond['id']}-{n:02d}",
        "p": [rng.randint(lo, hi), sex],
        "gold": gold,
        "acc": acc,
        "open": opening,
        "vol": vols,
        "f": [[s, kinds[s], texts[s], rng.choice(POOL[s])] for s in order if s in texts],
        "advice": advice,
        "why": cond["why"],
    }


def plan(entry: dict[str, Any], cond: dict[str, Any], rng: random.Random) -> tuple[list[str], list[str]]:
    """The slots to ask, in order, and the slots a low-acuity decision may not skip. Stops by the rule in the
    module docstring; never looks ahead."""
    gold = entry["gold"]
    kinds = {slot: kind for slot, kind, _, _ in entry["f"]}
    mh = bool(cond.get("mh"))
    default = [*SYMPTOM_SLOTS_MH, "hist"] if mh else SYMPTOM
    screens = [s for s in cond.get("screens", default) if s in kinds and s != "s1"]
    sym = [s for s in screens if s not in OBJECTIVE]
    obj = [o for o in OBJECTIVE if o in kinds]
    rng.shuffle(sym)
    rng.shuffle(obj)
    if rng.random() < 0.5 and "vitals" in obj:  # many clinicians check observations early
        obj.remove("vitals")
        obj.insert(0, "vitals")
    k = rng.randint(1, 4)
    order = ["s1", *sym[:k], *obj, *sym[k:]]
    if gold in LOW_ACUITY:
        extras = [s for s in ("tests", "exam") if s in kinds and (mh or cond.get(s) or rng.random() < 0.25)]
        required = ["s1", *screens, *(["vitals"] if "vitals" in kinds and not mh else [])]
        wanted = {*required, *extras}
        return [s for s in order if s in wanted], required
    asked: list[str] = []
    for slot in order:
        asked.append(slot)
        if kinds[slot] == "red_flag":
            for follow in cond.get(
                "after_rf", ["vitals"]
            ):  # e.g. never decide an urgent level without vitals
                if follow in kinds and follow not in asked:
                    asked.append(follow)
            break
    return asked, []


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
    elif state["found"] and next_slot in ("si", "plan"):
        b = f"A red flag, so I should assess the risk directly: {focus}."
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
    obs = " and the vital signs are reassuring" if "vitals" in asked else ""
    return rng.choice(
        [
            f"No red flags on screening ({checked}){obs}. The decision is {level}.",
            f"Screening of {checked} turned up nothing serious. I am comfortable with {level}.",
        ]
    )


def episode(entry: dict[str, Any], cond: dict[str, Any], case: Case, rng: random.Random) -> dict[str, Any]:
    """One SFT row (with `reasoning_content`) for a drawn case."""
    slots, required = plan(entry, cond, rng)
    by_slot = {slot: (kind, text) for slot, kind, text, _ in entry["f"]}
    questions = {slot: question for slot, _, _, question in entry["f"]}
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
    use_evidence = red and level not in LOW_ACUITY and not cond.get("mh")
    advice = advice_from_evidence(entry, red) if use_evidence else entry["advice"]
    final = thought_final(entry, red, slots, rng)
    messages.append(call("dispose", {"level": level, "advice": advice}, final))
    messages.append({"role": "tool", "name": "dispose", "content": "Decision recorded."})
    return {
        "case_id": case.id,
        "persona": "plain",
        "teacher": "policy-seed-v6",
        "slots": slots,
        "required": required,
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
        need = set(row["required"]) - set(slots)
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
            entry = draw_v6(cond, n + 1, rng)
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
    out = ["## Seed v6 (generated by `python -m triage_gym.data.seedset`)", ""]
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
