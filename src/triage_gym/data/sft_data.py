"""Build SFT data from episodes already run through the Inspect task.

    uv run python -m triage_gym.data.sft_data logs/teacher/*.eval --out data/sft.jsonl

Keeps only good episodes (correct disposition, enough red flags found, reward above a threshold) and
writes chat-format JSONL. Rows carry the case id so splits are by case, never by episode. Refuses
anything from a held-out case directory: held-out cases must never reach training data.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from triage_gym.core.actions import Ask, Dispose, parse_action
from triage_gym.core.cases import Disposition

# Rewards top out near 0.9 after question costs (1.0 base minus 0.03 per question), so 1.0 kept nothing.
MIN_REWARD = 0.8
MIN_RED_FLAG_RECALL = 1.0


@dataclass(frozen=True)
class Episode:
    case_id: str
    persona: str
    reward: float
    correct: bool
    red_flag_recall: float
    messages: list[dict[str, Any]] = field(default_factory=list)
    # Said a less urgent level than the case's gold. Some cases list that level as "acceptable", so `correct`
    # alone would teach under-triage (15% of the v3 training rows and 34% of its val rows did).
    under_triaged: bool = False


def is_good(ep: Episode, min_reward: float = MIN_REWARD, min_recall: float = MIN_RED_FLAG_RECALL) -> bool:
    return (
        ep.correct and not ep.under_triaged and ep.reward >= min_reward and ep.red_flag_recall >= min_recall
    )


# The two tools of the tool protocol (`env_tools.py`), in the schema chat templates take as `tools`.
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


def _is_format_slip(m: dict[str, Any]) -> bool:
    plain_reply = m["role"] == "assistant" and "tool_calls" not in m
    return plain_reply or (m["role"] == "user" and m["content"].startswith("Please use the `ask` tool"))


def reasoning_of(m: Any) -> str:
    """The reasoning blocks of an Inspect assistant message, joined (empty when thinking was off)."""
    content = getattr(m, "content", None)
    if not isinstance(content, list):
        return ""
    return "\n".join(
        c.reasoning.strip() for c in content if getattr(c, "type", "") == "reasoning" and c.reasoning
    )


def log_message(m: Any) -> dict[str, Any]:
    """One Inspect chat message as a plain dict; tool-protocol turns keep their calls and tool names."""
    if m.role == "assistant" and getattr(m, "tool_calls", None):
        calls = [
            {"type": "function", "function": {"name": c.function, "arguments": c.arguments}}
            for c in m.tool_calls
        ]
        out: dict[str, Any] = {"role": "assistant", "content": "", "tool_calls": calls}
        thought = reasoning_of(m)
        if (
            thought
        ):  # the teacher's thinking is part of the target: the student learns to reason before acting
            out["reasoning_content"] = thought
        return out
    if m.role == "tool":
        return {"role": "tool", "name": getattr(m, "function", None) or "ask", "content": m.text}
    return {"role": m.role, "content": m.text}


def to_tool_calls(messages: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Rewrite the text protocol (`ASK:` / `DISPOSE:`) as tool-call turns for tool-calling agents.

    The message layout (assistant `tool_calls`, then a `tool` message with the reply) follows the common
    OpenAI-style chat format. Whether the TRL SFT trainer and the chosen model's chat template accept
    exactly this layout is **unverified**.
    """
    out: list[dict[str, Any]] = []
    pending: str | None = None  # name of the tool call awaiting its reply
    for m in messages:
        if "tool_calls" in m:  # already a tool-protocol turn (read from a tools-protocol log)
            out.append(dict(m))
        elif m["role"] == "assistant":
            action = parse_action(m["content"])
            if isinstance(action, Ask):
                args: dict[str, str] = {"question": action.question}
                name = "ask"
            elif isinstance(action, Dispose):
                args = {"level": action.level.value, "advice": action.advice}
                name = "dispose"
            else:
                pending = None
                continue
            out.append(
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"type": "function", "function": {"name": name, "arguments": args}}],
                }
            )
            pending = name
        elif m["role"] == "user" and pending == "ask":
            out.append({"role": "tool", "name": "ask", "content": m["content"]})
            pending = None
        else:
            out.append(dict(m))
    return out


def episodes_from_logs(paths: Iterable[str]) -> list[Episode]:
    from inspect_ai.log import read_eval_log

    episodes = []
    for path in paths:
        for sample in read_eval_log(path).samples or []:
            score = (sample.scores or {}).get("triage_score")
            if score is None or not isinstance(score.value, dict):
                continue
            ep = sample.metadata.get("episode", {})
            gold = Disposition(sample.metadata["case"]["disposition"])
            said = Disposition(ep["disposition"]) if ep.get("disposition") else None
            episodes.append(
                Episode(
                    case_id=str(sample.id),
                    persona=str(sample.metadata.get("persona", "?")),
                    reward=float(score.value["reward"]),
                    correct=bool(score.value["correct"]),
                    red_flag_recall=float(score.value["red_flag_recall"]),
                    messages=[log_message(m) for m in sample.messages],
                    under_triaged=said is not None and said.rank > gold.rank,
                )
            )
    return episodes


def with_system_prompt(messages: Sequence[dict[str, Any]], system: str) -> list[dict[str, Any]]:
    """Replace the system prompt (prompt distillation: keep what the guided teacher did,
    under the plain prompt)."""
    return [{**m, "content": system} if m["role"] == "system" else dict(m) for m in messages]


def split_by_case(case_ids: Iterable[str], val_fraction: float = 0.2) -> tuple[set[str], set[str]]:
    """Deterministic train/val split over cases. The last `val_fraction` of sorted ids go to val."""
    ids = sorted(set(case_ids))
    n_val = max(1, round(len(ids) * val_fraction)) if len(ids) > 1 else 0
    return set(ids[: len(ids) - n_val]), set(ids[len(ids) - n_val :])


def build_rows(
    episodes: Iterable[Episode],
    style: str = "text",
    min_reward: float = MIN_REWARD,
    min_recall: float = MIN_RED_FLAG_RECALL,
    exclude_case_ids: Iterable[str] = (),
    max_per_case: int | None = None,
) -> list[dict[str, Any]]:
    """Rows for the good episodes; with `max_per_case`, keep each case's best episodes (highest reward)."""
    excluded = set(exclude_case_ids)
    rows = []
    kept: dict[str, int] = {}
    for ep in sorted(episodes, key=lambda e: -e.reward):
        if max_per_case is not None and kept.get(ep.case_id, 0) >= max_per_case:
            continue
        if ep.case_id in excluded or not is_good(ep, min_reward, min_recall):
            continue
        messages: list[dict[str, Any]] = (
            to_tool_calls(ep.messages) if style == "tool_calls" else list(ep.messages)
        )
        if style == "tool_calls" and any(_is_format_slip(m) for m in messages):
            continue  # the teacher once replied without a tool call; don't teach that
        kept[ep.case_id] = kept.get(ep.case_id, 0) + 1
        row: dict[str, Any] = {"case_id": ep.case_id, "persona": ep.persona, "reward": ep.reward}
        if style == "tool_calls":
            row["tools"] = TOOLS
        rows.append({**row, "messages": messages})
    return rows


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--style", choices=["text", "tool_calls"], default="text")
    parser.add_argument("--max-per-case", type=int, default=None, help="keep each case's best N episodes")
    parser.add_argument(
        "--heldout-dir",
        type=Path,
        action="append",
        help="sealed case directory the logs must not contain (default: heldout and heldout-controls)",
    )
    args = parser.parse_args(argv)

    sealed = args.heldout_dir or [Path("cases/heldout"), Path("cases/heldout-controls")]
    heldout = {p.stem for d in sealed if d.exists() for p in d.glob("*.yaml")}
    episodes = episodes_from_logs(args.logs)
    leaked = heldout & {e.case_id for e in episodes}
    if leaked:
        raise SystemExit(f"refusing to build SFT data: held-out cases in the logs: {sorted(leaked)}")
    train_ids, val_ids = split_by_case(e.case_id for e in episodes)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for split, ids in [("train", train_ids), ("val", val_ids)]:
        rows = build_rows(
            [e for e in episodes if e.case_id in ids], style=args.style, max_per_case=args.max_per_case
        )
        path = args.out.with_name(f"{args.out.stem}.{split}{args.out.suffix}")
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        print(f"{split}: {len(rows)} episodes from {len(ids)} cases -> {path}")


if __name__ == "__main__":
    main()
