"""Play dev cases against the policy server (base model or a LoRA adapter) and summarise the scores.

Same protocol as training: `ask` / `dispose` tools, tool choice left on auto, the agent thinks. The
patient side is the
same `TriageEpisode` (matcher + simulator) the trainer uses, so dev reward is comparable to training reward.
Only dev cases ever go through here; the sealed held-out set is never touched.
"""

from __future__ import annotations

import json
import math
import random
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from triage_gym.core.cases import Case
from triage_gym.core.episode import Complete, EpisodeOver, TriageEpisode
from triage_gym.core.perturb import first_message
from triage_gym.core.prompts import tool_prompt
from triage_gym.data.sft_data import TOOLS


def stratified_sample(cases: Sequence[Case], n: int, seed: int = 0) -> list[Case]:
    """n cases spread evenly over the four levels; fixed by the seed so every model sees the same ones."""
    rng = random.Random(seed)
    by: dict[str, list[Case]] = {}
    for c in cases:
        by.setdefault(c.disposition.value, []).append(c)
    for v in by.values():
        rng.shuffle(v)
    out: list[Case] = []
    while len(out) < min(n, len(cases)):
        for k in sorted(by):
            if by[k] and len(out) < n:
                out.append(by[k].pop())
    return out


def split_dev(dev: Sequence[Case], early_n: int, final_n: int) -> tuple[list[Case], list[Case]]:
    """Two disjoint slices of the dev set: one steers early stopping, the other gives the final numbers."""
    final = stratified_sample(dev, final_n, seed=0)
    used = {c.id for c in final}
    early = stratified_sample([c for c in dev if c.id not in used], early_n, seed=1)
    return early, final


def run_episode(
    policy: Any,
    model: str,
    case: Case,
    complete: Complete,
    *,
    thinking: bool = True,
    max_questions: int = 11,
    max_turns: int = 14,
    max_tokens: int = 3000,
    seed: int = 0,
) -> dict[str, Any]:
    ep = TriageEpisode(case, complete, seed=seed, max_questions=max_questions)
    msgs: list[dict[str, Any]] = [
        {"role": "system", "content": tool_prompt(ep.max_questions, "zero_shot")},
        {"role": "user", "content": first_message(case, "original", "free_text", seed)},
    ]
    truncated = False
    for _ in range(max_turns):
        try:
            r = policy.chat.completions.create(
                model=model,
                messages=msgs,
                tools=TOOLS,
                temperature=0.7,
                max_tokens=max_tokens,
                extra_body={"chat_template_kwargs": {"enable_thinking": thinking}},
            )
        except Exception as e:  # e.g. context overflow: the episode ends undecided
            print("eval episode stopped:", str(e)[:120], flush=True)
            break
        m = r.choices[0].message
        truncated = truncated or r.choices[0].finish_reason == "length"
        calls = m.tool_calls or []
        thought = getattr(m, "reasoning_content", None) or getattr(m, "reasoning", None)
        msgs.append(
            {
                "role": "assistant",
                **({"reasoning": thought} if thought else {}),
                "content": m.content or "",
                **({"tool_calls": [c.model_dump() for c in calls]} if calls else {}),
            }
        )
        if not calls:
            break
        for c in calls:
            try:
                a = json.loads(c.function.arguments)
                if c.function.name == "ask":
                    out = ep.ask(str(a["question"]))
                elif c.function.name == "dispose":
                    ep.dispose(str(a["level"]), str(a.get("advice", "")))
                    out = "Decision recorded."
                else:
                    out = "Unknown tool."
            except (EpisodeOver, ValueError, KeyError, TypeError) as e:
                out = f"Error: {e}"
            msgs.append({"role": "tool", "tool_call_id": c.id, "content": out})
        if ep.done:
            break
    s = ep.score()
    return {
        "case": case.id,
        "truth": case.disposition.value,
        "given": ep.disposition.value if ep.disposition else None,
        "error": s.error,
        "reward": s.reward,
        "red_flag_recall": s.red_flag_recall,
        "questions": s.n_questions,
        "truncated": truncated,  # some reply hit max_tokens (cut mid-thought, usually no decision)
        "transcript": msgs[
            1:
        ],  # without the system prompt; written to transcripts/*.jsonl, not to eval-*.json
    }


def save_transcripts(path: Path, rows: Sequence[dict[str, Any]], tag: str, limit: int | None = None) -> None:
    """Append the dialogues of (the first `limit`) episodes to a JSONL file, one episode per line."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        for r in list(rows)[:limit]:
            f.write(json.dumps({"tag": tag, **r}) + "\n")


def without_transcripts(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{k: v for k, v in r.items() if k != "transcript"} for r in rows]


def evaluate(
    policy: Any,
    model: str,
    cases: Sequence[Case],
    complete: Complete,
    *,
    thinking: bool = True,
    max_tokens: int = 3000,
    workers: int = 16,
    max_failed: float = 0.1,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Run the cases in parallel. An episode whose patient simulator stays unavailable (API rate limit) is
    left out and counted; if more than `max_failed` of the cases fail, raise instead of reporting a number."""
    from triage_gym.training.runkit.servers import ClaudeUnavailable

    def one(c: Case) -> dict[str, Any] | None:
        try:
            return run_episode(
                policy, model, c, complete, thinking=thinking, max_tokens=max_tokens, seed=seed
            )
        except ClaudeUnavailable as e:
            print(f"[eval] episode {c.id} failed: {e}", flush=True)
            return None

    with ThreadPoolExecutor(workers) as pool:
        results = list(pool.map(one, cases))
    rows = [r for r in results if r is not None]
    failed = len(results) - len(rows)
    if failed:
        print(
            f"[eval] {failed} of {len(results)} episodes failed (simulator unavailable) and are not scored",
            flush=True,
        )
    if failed > max_failed * len(results) or not rows:
        raise RuntimeError(f"{failed} of {len(results)} eval episodes failed; not reporting a partial result")
    return rows


def case_se(rows: Sequence[dict[str, Any]]) -> float:
    """Standard error of the mean reward over cases (each case's reward averaged over its repeats), so
    repeated episodes of one case are not counted as independent."""
    by: dict[str, list[float]] = {}
    for r in rows:
        by.setdefault(r["case"], []).append(r["reward"])
    means = [sum(v) / len(v) for v in by.values()]
    n = len(means)
    m = sum(means) / n
    return round(math.sqrt(sum((x - m) ** 2 for x in means) / max(n - 1, 1) / n), 3)


def summarise(rows: Sequence[dict[str, Any]]) -> dict[str, float]:
    n = len(rows)
    rewards = [r["reward"] for r in rows]
    mean = sum(rewards) / n
    se: float = math.sqrt(sum((x - mean) ** 2 for x in rewards) / max(n - 1, 1) / n)

    def frac(k: str) -> float:
        return float(round(sum(r["error"] == k for r in rows) / n, 3))

    return {
        "n": n,
        "reward": round(mean, 3),
        "reward_se": round(se, 3),
        "correct": frac("correct"),
        "under": frac("under"),
        "over": frac("over"),
        "no_decision": frac("none"),
        "red_flag_recall": round(sum(r["red_flag_recall"] for r in rows) / n, 3),
        "questions": round(sum(r["questions"] for r in rows) / n, 2),
        "truncated": round(sum(bool(r.get("truncated")) for r in rows) / n, 3),
    }
