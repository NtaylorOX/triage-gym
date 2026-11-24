"""Quality gate and SFT-row builder for hand-authored (not simulated) triage episodes.

    uv run python -m triage_gym.data.episode_gate data/pilot/episodes*.yaml --out data/sft-claude.jsonl

An authored episode lists the agent's questions, the case facts each question unlocks, and the final
disposition. The patient's reply is built from the unlocked facts' own text, so every reply is grounded
in the case. The gate checks the things the simulated teacher got wrong or that we care about:
a decision was made, it is an acceptable label, every red flag was asked about, the questions stay
within budget, and nothing outside the case was revealed. It cannot check that a question really unlocks
the fact it is credited with (the LLM matcher does that in the simulated runs): that is the author's claim.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from triage_gym.core.cases import Case, Disposition, load_case
from triage_gym.core.perturb import first_message
from triage_gym.core.prompts import tool_prompt
from triage_gym.core.scoring import score_episode
from triage_gym.data.sft_data import TOOLS

MAX_QUESTIONS = 11  # as in the tool prompt for max_turns=12
NO_FACT_REPLY = "I'm not sure, I haven't noticed anything else."
SEALED = ("heldout", "heldout-controls")

# Lower than the 0.8 used for simulated logs: the nine-question screening battery costs 0.27 on its own.
MIN_AUTHORED_REWARD = 0.7


@dataclass(frozen=True)
class Turn:
    ask: str
    reveals: list[str] = field(default_factory=list)
    reply_extra: str = ""  # reply text that is NOT a case fact; counted and reported


@dataclass(frozen=True)
class AuthoredEpisode:
    case_id: str
    turns: list[Turn]
    level: str
    advice: str
    note: str = ""


def load_episodes(path: Path) -> list[AuthoredEpisode]:
    raw = yaml.safe_load(path.read_text())
    return [
        AuthoredEpisode(
            case_id=e["case"],
            turns=[Turn(t["ask"], t.get("reveals", []), t.get("reply_extra", "")) for t in e["turns"]],
            level=e["dispose"]["level"],
            advice=e["dispose"]["advice"],
            note=e.get("note", ""),
        )
        for e in raw
    ]


def reply_for(case: Case, turn: Turn) -> str:
    parts = [case.fact(i).text for i in turn.reveals] + ([turn.reply_extra] if turn.reply_extra else [])
    return " ".join(parts) or NO_FACT_REPLY


def check_episode(case: Case, ep: AuthoredEpisode) -> list[str]:
    """Reasons to reject the episode; an empty list means it passes the gate."""
    problems: list[str] = []
    try:
        level = Disposition(ep.level)
    except ValueError:
        return [f"no valid decision: {ep.level!r}"]
    if not ep.advice.strip():
        problems.append("empty advice")
    if level not in case.acceptable:
        problems.append(f"label {level.value} not acceptable (gold {case.disposition.value})")
    elif level.rank > case.disposition.rank:  # never teach under-triage, even when the case allows it
        problems.append(f"label {level.value} is less urgent than gold {case.disposition.value}")
    if len(ep.turns) > MAX_QUESTIONS:
        problems.append(f"{len(ep.turns)} questions > {MAX_QUESTIONS}")
    asked = [t.ask.strip().lower() for t in ep.turns]
    if len(set(asked)) != len(asked):
        problems.append("repeated question")
    hidden = {f.id for f in case.hidden}
    revealed: list[str] = []
    for t in ep.turns:
        for fid in t.reveals:
            if fid not in hidden:
                problems.append(f"fact {fid!r} is not a hidden fact of the case")
            elif fid in revealed:
                problems.append(f"fact {fid!r} revealed twice")
            revealed.append(fid)
        if not t.ask.strip().endswith("?"):
            problems.append(f"question does not end with '?': {t.ask!r}")
    missed = {f.id for f in case.red_flags} - set(revealed)
    if missed:
        problems.append(f"red flags never asked about: {sorted(missed)}")
    score = score_episode(case, level, [f.id for f in case.volunteered] + revealed, len(ep.turns))
    if score.reward < MIN_AUTHORED_REWARD:
        problems.append(f"reward {score.reward:.2f} < {MIN_AUTHORED_REWARD}")
    return problems


def to_row(case: Case, ep: AuthoredEpisode) -> dict[str, Any]:
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": tool_prompt(MAX_QUESTIONS, "checklist")},
        {"role": "user", "content": first_message(case)},
    ]

    def call(name: str, args: dict[str, str]) -> dict[str, Any]:
        return {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"type": "function", "function": {"name": name, "arguments": args}}],
        }

    for t in ep.turns:
        messages += [
            call("ask", {"question": t.ask}),
            {"role": "tool", "name": "ask", "content": reply_for(case, t)},
        ]
    messages += [
        call("dispose", {"level": ep.level, "advice": ep.advice}),
        {"role": "tool", "name": "dispose", "content": "Decision recorded."},
    ]
    revealed = [f.id for f in case.volunteered] + [i for t in ep.turns for i in t.reveals]
    reward = score_episode(case, Disposition(ep.level), revealed, len(ep.turns)).reward
    return {
        "case_id": case.id,
        "persona": "plain",
        "teacher": "claude-authored",
        "reward": round(reward, 3),
        "tools": TOOLS,
        "messages": messages,
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("episodes", type=Path, nargs="+")
    ap.add_argument("--cases", type=Path, default=Path("cases/train"))
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    if args.cases.name in SEALED:
        raise SystemExit(f"refusing to author training data from sealed cases: {args.cases}")
    rows, failed, n_extra = [], 0, 0
    authored = [ep for path in args.episodes for ep in load_episodes(path)]
    for ep in authored:
        case = load_case(args.cases / f"{ep.case_id}.yaml")
        n_extra += sum(bool(t.reply_extra) for t in ep.turns)
        problems = check_episode(case, ep)
        if problems:
            failed += 1
            print(f"FAIL {ep.case_id}: {'; '.join(problems)}")
            continue
        rows.append(to_row(case, ep))
    n = len(rows) + failed
    print(f"{len(rows)}/{n} pass the gate; replies with text not in the case: {n_extra}")
    if rows:
        qs = [sum(m["role"] == "tool" and m["name"] == "ask" for m in r["messages"]) for r in rows]
        mean_reward = sum(r["reward"] for r in rows) / len(rows)
        print(f"mean questions {sum(qs) / len(qs):.1f}, mean reward {mean_reward:.2f}")
    if args.out and rows:
        args.out.write_text("".join(json.dumps(r) + "\n" for r in rows))


if __name__ == "__main__":
    main()
