"""Convert MTMedDialog (DoctorAgent-RL) dialogues into triage cases and SFT episodes.

    uv run python -m triage_gym.data.mtmed unpack --rl MTMedDialog_RL.parquet --out data/mtmed/d.jsonl
    uv run python -m triage_gym.data.mtmed label data/mtmed/d.jsonl --out data/mtmed/labels.jsonl --limit 100
    uv run python -m triage_gym.data.mtmed build data/mtmed/d.jsonl data/mtmed/labels.jsonl --out data/mtmed

MTMedDialog has a free-text diagnosis and recommendation but no triage level and no red flags. The
disposition, acceptable set, red-flag turns and per-turn reasoning come from an LLM that reads the whole
dialogue. They are **reference labels, not validated by a clinician**, and the reasoning is written after the
fact, with the answer known. The source is derived from real, machine-translated consultations (IMCS21,
CHIP-MDCFNPC, MedDG) with upstream licences not checked, so everything under
`data/mtmed/` and `cases/mtmed*` stays private (see docs/external-dialogue-data.md).

Pure functions here (no network). The LLM call sits behind the `Labeller` type so it can be swapped or cached.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from triage_gym.core.cases import Case, Disposition, Fact, Patient
from triage_gym.data.sft_data import TOOLS

_AGE_SEX = re.compile(r"\((?P<sex>male|female)[,\s]+(?P<age>\d{1,3})\s*years?\s*old\)", re.IGNORECASE)


@dataclass(frozen=True)
class Turn:
    question: str
    answer: str


@dataclass(frozen=True)
class Dialogue:
    id: str
    self_report: str
    turns: list[Turn]
    diagnosis: str
    recommendation: str


@dataclass(frozen=True)
class Label:
    """LLM-written reference labels for one dialogue. Unvalidated."""

    disposition: Disposition
    acceptable: list[Disposition]
    red_flag_turns: list[int]  # indices into `Dialogue.turns` whose answer is a red flag
    turn_reasoning: list[str]  # one entry per turn, written before that turn's question
    final_reasoning: str
    advice: str  # the dispose advice, includes warning signs
    age: int | None = None
    sex: str | None = None
    keep: bool = True  # False: the labeller judged the chat too messy to learn from


Labeller = Callable[[Dialogue], Label]


def _join(parts: Iterable[Any]) -> str:
    return " ".join(str(p).strip() for p in parts if str(p).strip())


def dialogue_id(self_report: str) -> str:
    """Stable id from the opening text, so reruns and splits never depend on file order."""
    return "mtm-" + hashlib.sha1(self_report.encode()).hexdigest()[:10]


def parse_rl_row(patient_description: str, ground_truth: Any, patient_information: Iterable[Any]) -> Dialogue:
    """One row of `MTMedDialog_RL.parquet`; `ground_truth` is a dict with diagnosis and recommendation."""
    if isinstance(ground_truth, str):
        import ast

        ground_truth = ast.literal_eval(ground_truth)
    turns = [
        Turn(_join(t["doctor_question"]), _join(t["patient_response"]))
        for t in patient_information
        if t["doctor_question"] is not None
        and t["patient_response"] is not None
        and _join(t["doctor_question"])
        and _join(t["patient_response"])
    ]
    return Dialogue(
        id=dialogue_id(patient_description),
        self_report=patient_description.strip(),
        turns=turns,
        diagnosis=str(ground_truth["diagnosis"]).strip(),
        recommendation=str(ground_truth["recommendation"]).strip(),
    )


def parse_test_row(row: dict[str, Any]) -> Dialogue:
    """One entry of `MTMedDialog_test.json` (its dialogues are for dev only, never training)."""
    return parse_rl_row(
        row["self_report"],
        {"diagnosis": row["diagnosis"], "recommendation": row["recommendation"]},
        row["dialogue"],
    )


def usable(d: Dialogue, min_turns: int = 3, max_turns: int = 10) -> bool:
    """Drop shallow dialogues (nothing to learn about questioning) and ones with repeated questions."""
    qs = [t.question.lower() for t in d.turns]
    return min_turns <= len(d.turns) <= max_turns and len(set(qs)) == len(qs) and bool(d.recommendation)


def _clean_opening(self_report: str) -> str:
    return _AGE_SEX.sub("", self_report).strip()


def to_case(d: Dialogue, label: Label) -> Case:
    """The dialogue as a triage case: each answered question becomes one fact unlocked by that question."""
    m = _AGE_SEX.search(d.self_report)
    age = int(m["age"]) if m else label.age
    sex = m["sex"].lower() if m else label.sex
    if age is None or sex not in ("male", "female"):
        raise ValueError(f"{d.id}: no age/sex in the text or the label")
    red = set(label.red_flag_turns)
    facts = [
        Fact(
            id=f"{'rf' if i in red else 't'}{i + 1}",
            text=t.answer,
            kind="red_flag" if i in red else "supportive",
            reveal="on_ask",
            unlocked_by=t.question,
        )
        for i, t in enumerate(d.turns)
    ]
    acceptable = list(dict.fromkeys([label.disposition, *label.acceptable]))
    return Case(
        id=d.id,
        source="mtmeddialog-derived (labels by LLM, unvalidated)",
        patient=Patient(age=min(age, 120), sex=sex),  # type: ignore[arg-type]
        opening=_clean_opening(d.self_report),
        disposition=label.disposition,
        acceptable=acceptable,
        facts=facts,
        rationale=f"{d.diagnosis} {d.recommendation}",
    )


def to_episode(d: Dialogue, label: Label, system_prompt: str) -> dict[str, Any]:
    """An SFT row in the tool-call layout of `sft_data.build_rows(style="tool_calls")`, reasoning kept."""
    if len(label.turn_reasoning) != len(d.turns):
        raise ValueError(f"{d.id}: {len(label.turn_reasoning)} reasoning entries for {len(d.turns)} turns")

    def call(name: str, args: dict[str, str], thought: str) -> dict[str, Any]:
        return {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"type": "function", "function": {"name": name, "arguments": args}}],
            "reasoning_content": thought,
        }

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": _clean_opening(d.self_report)},
    ]
    for t, thought in zip(d.turns, label.turn_reasoning, strict=True):
        messages.append(call("ask", {"question": t.question}, thought))
        messages.append({"role": "tool", "name": "ask", "content": t.answer})
    messages.append(
        call("dispose", {"level": label.disposition.value, "advice": label.advice}, label.final_reasoning)
    )
    messages.append({"role": "tool", "name": "dispose", "content": "Decision recorded."})
    return {"case_id": d.id, "persona": "mtmed", "reward": 1.0, "tools": TOOLS, "messages": messages}


def split_ids(ids: Iterable[str], val_fraction: float = 0.05) -> tuple[set[str], set[str]]:
    """Deterministic split by hash of the id (the order of the source files never matters)."""
    train: set[str] = set()
    val: set[str] = set()
    for i in ids:
        (val if int(hashlib.sha1(i.encode()).hexdigest(), 16) % 1000 < val_fraction * 1000 else train).add(i)
    return train, val


# --- the LLM labeller -------------------------------------------------------------------------------------

LABEL_PROMPT = """\
You are helping build a synthetic triage dataset from a recorded doctor-patient consultation. Read it and
return ONE JSON object, nothing else, with these keys:
  "disposition": one of "emergency" (ambulance/A&E now), "urgent" (seen today), "routine" (GP within days),
                 "self_care" (home care). Decide how urgently THIS patient needs care.
  "acceptable": other defensible dispositions (always include "disposition"). Never list a
                 less urgent level than "disposition" unless a careful clinician would truly accept it.
  "red_flag_turns": 0-based indices of turns whose patient answer reveals a warning sign that raises urgency.
  "turn_reasoning": a list with one entry per turn: 1-3 sentences of what a triage nurse would be thinking
                 BEFORE asking that question, using only what was said in earlier turns.
  "final_reasoning": 2-4 sentences weighing the evidence for the disposition.
  "advice": what to do now and which warning signs mean seeking help sooner, in plain language.
  "keep": true if this is a usable example of triage questioning; false only if clearly broken
                 (the doctor is just chatting, answers do not match the questions, nothing useful is learned).
  "age", "sex": integer and "male"/"female", only if the text gives them, else null.
This is research data, not medical advice.

Opening: {opening}
{turns}
Recorded diagnosis: {diagnosis}
Recorded recommendation: {recommendation}
"""


def render_prompt(d: Dialogue) -> str:
    turns = "\n".join(
        f"Turn {i}: doctor asked: {t.question}\n        patient: {t.answer}" for i, t in enumerate(d.turns)
    )
    return LABEL_PROMPT.format(
        opening=d.self_report, turns=turns, diagnosis=d.diagnosis, recommendation=d.recommendation
    )


def parse_label(raw: str, n_turns: int) -> Label:
    """Parse the model reply; malformed replies raise and the caller drops the dialogue, never repairs it."""
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    if not m:
        raise ValueError("no JSON object in the reply")
    j = json.loads(m.group(0))
    disp = Disposition(j["disposition"])
    # Never accept a less urgent level than the label: that taught under-triage before (experiment log 9-12).
    acceptable = [a for a in map(Disposition, j.get("acceptable", [])) if a.rank <= disp.rank] or [disp]
    reasoning = [re.sub(r"^\s*Turn \d+\s*[:.-]\s*", "", str(r)).strip() for r in j["turn_reasoning"]]
    if len(reasoning) != n_turns or not all(reasoning):
        raise ValueError(f"expected {n_turns} non-empty reasoning entries")
    flags = sorted({int(i) for i in j.get("red_flag_turns", []) if 0 <= int(i) < n_turns})
    sex = j.get("sex")
    return Label(
        disposition=disp,
        acceptable=acceptable,
        red_flag_turns=flags,
        turn_reasoning=reasoning,
        final_reasoning=str(j["final_reasoning"]).strip(),
        advice=str(j["advice"]).strip(),
        age=int(j["age"]) if j.get("age") is not None else None,
        sex=sex if sex in ("male", "female") else None,
        keep=bool(j.get("keep", True)),
    )


def label_to_json(label: Label) -> dict[str, Any]:
    return {
        "disposition": label.disposition.value,
        "acceptable": [a.value for a in label.acceptable],
        "red_flag_turns": label.red_flag_turns,
        "turn_reasoning": label.turn_reasoning,
        "final_reasoning": label.final_reasoning,
        "advice": label.advice,
        "age": label.age,
        "sex": label.sex,
        "keep": label.keep,
    }


def dialogue_to_json(d: Dialogue) -> dict[str, Any]:
    return {
        "id": d.id,
        "self_report": d.self_report,
        "turns": [{"question": t.question, "answer": t.answer} for t in d.turns],
        "diagnosis": d.diagnosis,
        "recommendation": d.recommendation,
    }


def dialogue_from_json(j: dict[str, Any]) -> Dialogue:
    return Dialogue(
        j["id"],
        j["self_report"],
        [Turn(t["question"], t["answer"]) for t in j["turns"]],
        j["diagnosis"],
        j["recommendation"],
    )


# --- CLI ----------------------------------------------------------------------------------------------------


def _unpack(args: argparse.Namespace) -> None:
    import pandas as pd  # type: ignore[import-untyped]

    rows: list[Dialogue] = []
    if args.rl:
        for _, r in pd.read_parquet(args.rl).iterrows():
            desc = re.search(
                r"Patient's description: (.*?)\n\nDecide next action", r.prompt[0]["content"], re.DOTALL
            )
            rm = r.reward_model
            if desc:
                rows.append(parse_rl_row(desc.group(1), rm["ground_truth"], rm["patient_information"]))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    kept = list({d.id: d for d in rows if usable(d)}.values())
    args.out.write_text("".join(json.dumps(dialogue_to_json(d)) + "\n" for d in kept))
    print(f"{len(rows)} rows, {len(kept)} usable unique dialogues -> {args.out}")


def _label(args: argparse.Namespace) -> None:
    from triage_gym.data.mtmed_llm import nvidia_labeller

    labeller = nvidia_labeller(args.model)
    ds = [dialogue_from_json(json.loads(line)) for line in args.dialogues.read_text().splitlines()]
    done = (
        {json.loads(line)["id"] for line in args.out.read_text().splitlines()} if args.out.exists() else set()
    )
    todo = [d for d in ds if d.id not in done][: args.limit]
    ok = bad = 0

    def one(d: Dialogue) -> tuple[Dialogue, Label | Exception]:
        try:
            return d, labeller(d)
        except Exception as e:  # dropped and counted by the caller, never repaired
            return d, e

    with args.out.open("a") as f, ThreadPoolExecutor(args.workers) as pool:
        for d, res in pool.map(one, todo):
            if isinstance(res, Exception):
                bad += 1
                print(f"drop {d.id}: {type(res).__name__}: {res}")
                continue
            f.write(json.dumps({"id": d.id, **label_to_json(res)}) + "\n")
            f.flush()
            ok += 1
    print(f"labelled {ok}, dropped {bad}")


def _build(args: argparse.Namespace) -> None:
    import yaml

    from triage_gym.core.prompts import tool_prompt

    ds = {d.id: d for d in map(dialogue_from_json, map(json.loads, args.dialogues.read_text().splitlines()))}
    labels = {j["id"]: j for j in map(json.loads, args.labels.read_text().splitlines())}
    train_ids, _ = split_ids(labels)
    system = tool_prompt(args.max_questions)
    case_dir = args.out / "cases"
    case_dir.mkdir(parents=True, exist_ok=True)
    rows: dict[str, list[str]] = {"train": [], "val": []}
    n_case = skipped = dropped = 0
    for i, j in labels.items():
        d = ds[i]
        label = Label(
            Disposition(j["disposition"]),
            [Disposition(a) for a in j["acceptable"]],
            j["red_flag_turns"],
            j["turn_reasoning"],
            j["final_reasoning"],
            j["advice"],
            j["age"],
            j["sex"],
        )
        if not j.get("keep", True):
            dropped += 1
            continue
        try:
            case = to_case(d, label)
        except ValueError:
            skipped += 1
            continue
        (case_dir / f"{case.id}.yaml").write_text(
            yaml.safe_dump(case.model_dump(mode="json"), sort_keys=False)
        )
        n_case += 1
        rows["train" if i in train_ids else "val"].append(json.dumps(to_episode(d, label, system)))
    for split, lines in rows.items():
        (args.out / f"sft-mtmed.{split}.jsonl").write_text("".join(line + "\n" for line in lines))
        print(f"{split}: {len(lines)} episodes")
    print(f"{n_case} cases written to {case_dir}, {skipped} skipped (no age/sex), {dropped} judged too messy")


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    u = sub.add_parser("unpack")
    u.add_argument("--rl", type=Path, required=True)
    u.add_argument("--out", type=Path, required=True)
    u.set_defaults(fn=_unpack)
    lb = sub.add_parser("label")
    lb.add_argument("dialogues", type=Path)
    lb.add_argument("--out", type=Path, required=True)
    lb.add_argument("--limit", type=int, default=100)
    lb.add_argument("--workers", type=int, default=6)
    lb.add_argument("--model", default="nvidia/nemotron-3.5-lightning-30b-a3b")
    lb.set_defaults(fn=_label)
    b = sub.add_parser("build")
    b.add_argument("dialogues", type=Path)
    b.add_argument("labels", type=Path)
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--max-questions", type=int, default=10)
    b.set_defaults(fn=_build)
    args = p.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
