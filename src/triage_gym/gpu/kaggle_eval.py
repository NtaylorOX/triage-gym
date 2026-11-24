"""Score a served policy on dev cases with the tool protocol, against a served simulator.

    python -m triage_gym.gpu.kaggle_eval --policy-url http://localhost:8000/v1 --policy-model base \\
        --sim-url http://localhost:8001/v1 --sim-model sim --cases cases/dev-v5 --n 80 \\
        --out out/eval-base.json

Same protocol as TRL's rollouts: `ask` and `dispose` tools, `tool_choice` left on auto, thinking on, plain
persona, one episode per case. Scoring is `TriageEpisode.score()` (reward v3), so numbers are comparable
with the training reward. Cases are a fixed stratified sample (same cases for every model).
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from triage_gym.core.cases import Case, load_cases
from triage_gym.core.episode import Complete, EpisodeOver, TriageEpisode
from triage_gym.core.perturb import first_message
from triage_gym.core.prompts import tool_prompt

TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "ask",
            "description": "Ask the patient one question.",
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {"type": "string", "description": "The question to put to the patient."}
                },
                "required": ["question"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "dispose",
            "description": "Give the final triage decision. Call this once, when you are ready to decide.",
            "parameters": {
                "type": "object",
                "properties": {
                    "level": {
                        "type": "string",
                        "description": "One of emergency, urgent, routine, self_care.",
                    },
                    "advice": {
                        "type": "string",
                        "description": "What to do now, and which warning signs mean seeking help sooner.",
                    },
                },
                "required": ["level", "advice"],
            },
        },
    },
]


def stratified_sample(cases: list[Case], n: int, seed: int = 0) -> list[Case]:
    """`n` cases spread evenly over dispositions, fixed by `seed`, so every model sees the same ones."""
    rng = random.Random(seed)
    by: dict[str, list[Case]] = defaultdict(list)
    for c in cases:
        by[c.disposition.value].append(c)
    for v in by.values():
        rng.shuffle(v)
    out: list[Case] = []
    while len(out) < min(n, len(cases)):
        for k in sorted(by):
            if by[k] and len(out) < n:
                out.append(by[k].pop())
    return out


def run_episode(
    client: Any, model: str, case: Case, complete: Complete, max_turns: int, seed: int
) -> dict[str, Any]:
    ep = TriageEpisode(case, complete, seed=seed)
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": tool_prompt(ep.max_questions, "zero_shot")},
        {"role": "user", "content": first_message(case, "original", "free_text", seed)},
    ]
    end = "max_turns"
    for _ in range(max_turns):
        r = client.chat.completions.create(
            model=model,
            messages=messages,
            tools=TOOLS,
            temperature=0.7,
            max_tokens=3000,  # room to think before each tool call
            extra_body={"chat_template_kwargs": {"enable_thinking": True}},
        )
        msg = r.choices[0].message
        calls = msg.tool_calls or []
        messages.append(
            {
                "role": "assistant",
                "content": msg.content or "",
                **({"tool_calls": [c.model_dump() for c in calls]} if calls else {}),
            }
        )
        if not calls:
            end = "no_tool_call"
            break
        for c in calls:
            try:
                args = json.loads(c.function.arguments)
                if c.function.name == "ask":
                    out = ep.ask(str(args["question"]))
                elif c.function.name == "dispose":
                    ep.dispose(str(args["level"]), str(args.get("advice", "")))
                    out = "Decision recorded."
                else:
                    out = f"Unknown tool {c.function.name}."
            except (EpisodeOver, ValueError, KeyError, TypeError) as e:
                out = f"Error: {e}"
            messages.append({"role": "tool", "tool_call_id": c.id, "content": out})
        if ep.done:
            end = "decided"
            break
    s = ep.score()
    return {
        "case_id": case.id,
        "truth": case.disposition.value,
        "given": ep.disposition.value if ep.disposition else None,
        "error": s.error,
        "reward": s.reward,
        "red_flag_recall": s.red_flag_recall,
        "n_questions": s.n_questions,
        "end": end,
        "messages": messages,
    }


def summarise(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    rewards = [r["reward"] for r in rows]
    mean = sum(rewards) / n
    se = math.sqrt(sum((x - mean) ** 2 for x in rewards) / max(n - 1, 1) / n)

    def frac(kind: str) -> float:
        return round(sum(r["error"] == kind for r in rows) / n, 3)  # type: ignore[no-any-return]

    return {
        "n": n,
        "reward": round(mean, 3),
        "reward_se": round(se, 3),
        "correct": frac("correct"),
        "under": frac("under"),
        "over": frac("over"),
        "no_decision": frac("none"),
        "red_flag_recall": round(sum(r["red_flag_recall"] for r in rows) / n, 3),
        "questions": round(sum(r["n_questions"] for r in rows) / n, 2),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy-url", required=True)
    ap.add_argument("--policy-model", required=True)
    ap.add_argument("--sim-url", required=True)
    ap.add_argument("--sim-model", default="sim")
    ap.add_argument("--cases", default="cases/dev-v5")
    ap.add_argument("--n", type=int, default=80)
    ap.add_argument("--max-turns", type=int, default=14)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if "heldout" in a.cases:
        raise SystemExit("this script is for dev cases; the held-out set needs a full logged run")

    from openai import OpenAI

    from triage_gym.training.rl import remote_complete

    policy = OpenAI(base_url=a.policy_url, api_key="x", timeout=300, max_retries=3)
    complete = remote_complete(a.sim_url, "x", a.sim_model)
    cases = stratified_sample(load_cases(Path(a.cases)), a.n, a.seed)
    with ThreadPoolExecutor(a.workers) as pool:
        rows = list(
            pool.map(lambda c: run_episode(policy, a.policy_model, c, complete, a.max_turns, a.seed), cases)
        )
    summary = summarise(rows)
    print("EVAL", a.policy_model, json.dumps(summary), flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"summary": summary, "episodes": rows}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
