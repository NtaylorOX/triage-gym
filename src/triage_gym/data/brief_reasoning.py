"""Rewrite the reasoning of SFT episodes as brief, structured notes (about 30 to 100 tokens per turn).

    uv run python -m triage_gym.data.brief_reasoning data/sft-think.jsonl --out data/sft-brief.jsonl

Why: the long-reasoning SFT sets teach 250 to 750 tokens of thinking before every call (median 326 per
turn for the synthetic set), so GRPO rollouts hit the whole-episode token cap. DoctorAgent-RL
(arXiv 2505.19630) used a short per-question note (hypotheses, evidence, what to ask next). This keeps
everything else of an episode exactly as it was (system prompt, opening, questions, patient replies, level,
advice, tools): only the `reasoning_content` of each assistant turn is replaced. So real MTMedDialog
dialogues and the synthetic emergency cases stay, and the questions stay as varied as they were.

The rewriter sees the original reasoning and compresses it. It must only use what had been said before that
turn. That is requested in the prompt and checked only loosely, so the notes are unvalidated, like the labels.
The LLM call sits behind `Rewriter` so tests run offline. Results are cached per episode, so a rerun resumes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

Rewriter = Callable[[str, float], str]  # (prompt, temperature) -> reply text

MIN_TOKENS = 20  # a note shorter than this carries no hypotheses or evidence
MAX_TOKENS = 110  # target is 30 to 100; a little slack for the gate
LEVELS = ("emergency", "urgent", "routine", "self_care")

PROMPT = """\
You are compressing the reasoning notes of a triage nurse who is interviewing a patient, for a training set.
Below is a finished consultation. For EVERY assistant turn (each question, then the final decision) write a
brief structured note, as the nurse would think it just BEFORE acting on that turn.

A question note has exactly three parts on one line, 30 to 80 tokens in total:
  Leading: THE 1 TO 3 MOST LIKELY EXPLANATIONS, most likely first, plus any dangerous one still to rule out.
  Evidence: THE KEY FACTS HEARD SO FAR THAT MATTER (or "none yet" at the first turn).
  Next: WHAT THIS QUESTION WILL TEST OR RULE OUT, in your own words. Do NOT repeat the question itself.
The final note has three parts on one line, 40 to 90 tokens in total:
  Leading: THE MOST LIKELY EXPLANATION. Evidence: THE FACTS THAT DECIDE IT.
  Decision: THE LEVEL because THE REASON, naming any red flag.

Example question note:
  Leading: ectopic pregnancy or miscarriage; molar or cervical bleeding less likely.
  Evidence: positive test last
  week, bright red bleeding, cramps. Next: shoulder-tip pain or dizziness would point to internal bleeding.

Rules:
- Use ONLY what the patient had said BEFORE that turn: the opening and the answers to EARLIER questions. The
  answer printed under turn k is NOT yet known when turn k is written, so Evidence of turn k must not use it.
  Never mention a later answer, a number first given later, or (in a question note) the final level.
- Keep the original thinking's real reasoning and conclusions; drop its chatter, self-talk and repetition.
- Plain clinical shorthand, no markdown, no angle brackets, no line breaks inside a note.
- Reply with exactly {n} lines, one per turn, each starting with "Turn K:" and then the note. Nothing else.

Patient opening: {opening}

{turns}
"""


def _tool_call(m: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    c = m["tool_calls"][0]["function"]
    return c["name"], c["arguments"]


def render_prompt(row: dict[str, Any]) -> str:
    msgs = row["messages"]
    lines: list[str] = []
    k = 0
    for i, m in enumerate(msgs):
        if m["role"] != "assistant":
            continue
        name, args = _tool_call(m)
        original = (m.get("reasoning_content") or "").strip()
        if name == "ask":
            reply = next((x["content"] for x in msgs[i + 1 :] if x["role"] == "tool"), "")
            lines.append(f"Turn {k}: nurse asks: {args['question']}\n        patient answers: {reply}")
        else:
            lines.append(f"Turn {k} (final): nurse decides {args['level']}. Advice: {args['advice']}")
        if original:
            lines.append(f"        original thinking before turn {k}: {original}")
        k += 1
    return PROMPT.format(n=k, opening=msgs[1]["content"], turns="\n".join(lines))


TURN_PROMPT = """\
You are writing ONE brief reasoning note of a triage nurse who is interviewing a patient, for a training set.
Below is the consultation up to the moment the nurse acts on turn {k}. {what}
Write the note the nurse thinks just BEFORE this action, from only what is shown. The patient's reply to
this action has NOT happened yet.

{format}
Rules: plain clinical shorthand on ONE line, no markdown, no angle brackets, no "Turn" prefix. Keep the real
reasoning and conclusion of the original thinking, drop its chatter. Reply with the note only.

Patient opening: {opening}

{history}
"""

_QUESTION_FORMAT = """\
Three parts, 30 to 80 tokens in total:
  Leading: the 1 to 3 most likely explanations, most likely first, plus any dangerous one still to rule out.
  Evidence: the key facts heard so far that matter (or "none yet" at the first turn).
  Next: what this question will test or rule out, in your own words. Do not repeat the question.
Example: Leading: ectopic pregnancy or miscarriage; cervical bleeding less likely. Evidence: positive test,
bright red bleeding, cramps. Next: shoulder-tip pain or dizziness would point to internal bleeding."""

_FINAL_FORMAT = """\
Three parts, 40 to 90 tokens in total:
  Leading: the most likely explanation. Evidence: the facts that decide it.
  Decision: the level because the reason, naming any red flag.
Start your reply with the word "Leading:"."""


def render_turn_prompt(row: dict[str, Any], k: int, with_original: bool = True) -> str:
    """Prompt for the note of assistant turn `k`: earlier turns with their answers, turn k's action alone."""
    msgs = row["messages"]
    assistant = [i for i, m in enumerate(msgs) if m["role"] == "assistant"]
    lines: list[str] = []
    for j, i in enumerate(assistant[: k + 1]):
        name, args = _tool_call(msgs[i])
        if name == "ask":
            lines.append(f"Turn {j}: nurse asks: {args['question']}")
            if j < k:
                lines.append(f"        patient answers: {msgs[i + 1]['content']}")
        else:
            lines.append(f"Turn {j} (final): nurse decides {args['level']}. Advice: {args['advice']}")
    original = (msgs[assistant[k]].get("reasoning_content") or "").strip()
    if original and with_original:
        lines.append(f"Original thinking before turn {k}: {original}")
    final = _tool_call(msgs[assistant[k]])[0] != "ask"
    what = (
        "The nurse is now about to give the final decision."
        if final
        else "The nurse is about to ask the last question shown."
    )
    return TURN_PROMPT.format(
        k=k,
        what=what,
        format=_FINAL_FORMAT if final else _QUESTION_FORMAT,
        opening=msgs[1]["content"],
        history="\n".join(lines),
    )


def parse_notes(raw: str, n: int) -> list[str]:
    """The notes of a reply, one per `Turn K:` line; malformed replies raise and the caller retries."""
    found: dict[int, str] = {}
    for m in re.finditer(r"^\s*Turn\s+(\d+)\s*(?:\(final\))?\s*:\s*(.+)$", raw, re.MULTILINE):
        found[int(m[1])] = re.sub(r"\s+", " ", m[2]).strip().strip("<>").strip()
    if sorted(found) != list(range(n)):
        raise ValueError(f"expected turns 0 to {n - 1}, got {sorted(found)}")
    return [found[i] for i in range(n)]


def check_note(note: str, final: bool, level: str | None, count_tokens: Callable[[str], int]) -> None:
    """Gate for one note: structure, length, and no leaked level in a question turn."""
    needed = ("Leading:", "Evidence:", "Decision:") if final else ("Leading:", "Evidence:", "Next:")
    for key in needed:
        if key not in note:
            raise ValueError(f"missing {key!r}: {note[:80]}")
    n = count_tokens(note)
    if not MIN_TOKENS <= n <= MAX_TOKENS:
        raise ValueError(f"{n} tokens, outside {MIN_TOKENS} to {MAX_TOKENS}: {note[:80]}")
    if final and level and level not in note.lower().replace(" ", "_"):
        raise ValueError(f"final note does not name the level {level}: {note[:80]}")
    if not final and re.search(r"decision\s*:", note, re.IGNORECASE):
        raise ValueError(f"question note already decides: {note[:80]}")


_WORDS = {
    w: str(i)
    for i, w in enumerate(
        ["one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve"], 1
    )
}


def _numbers(text: str) -> set[str]:
    """Digits in `text`, with number words (one to twelve, once, twice, "a week") folded to digits."""
    t = text.lower()
    t = re.sub(r"\b(?:a|an)\s+(?=(?:day|week|month|year|hour|minute|couple)s?\b)", "1 ", t)
    t = re.sub(r"\b(once|twice|thrice)\b", lambda m: {"once": "1", "twice": "2", "thrice": "3"}[m[1]], t)
    t = re.sub(r"\b[a-z]+\b", lambda m: _WORDS.get(m[0], m[0]), t)
    return set(re.findall(r"\d+(?:\.\d+)?", t))


def unseen_numbers(row: dict[str, Any], notes: Sequence[str]) -> list[str]:
    """Numbers a note cites that the patient had not yet said when that note was written (hindsight leaks).

    Catches the clearest leak (a value or duration only revealed in the answer to the question the note
    precedes). Leaks that use words rather than numbers are NOT caught.
    """
    msgs = row["messages"]
    seen = _numbers(msgs[1]["content"])
    bad: list[str] = []
    it = iter(notes)
    for i, m in enumerate(msgs):
        if m["role"] != "assistant":
            continue
        note = next(it, None)
        if note is None:
            break
        evidence = re.search(r"Evidence:(.*?)(?:Next:|Decision:|$)", note, re.S)
        bad += sorted(_numbers(evidence[1]) - seen) if evidence else []
        if i + 1 < len(msgs) and msgs[i + 1]["role"] == "tool":
            seen |= _numbers(msgs[i + 1]["content"])
        seen |= _numbers(str(m["tool_calls"][0]["function"]["arguments"].get("question", "")))
    return bad


def apply_notes(row: dict[str, Any], notes: Sequence[str]) -> dict[str, Any]:
    """A copy of the episode with each assistant turn's reasoning replaced by its note."""
    out: dict[str, Any] = json.loads(json.dumps(row))
    it = iter(notes)
    for m in out["messages"]:
        if m["role"] == "assistant":
            m["reasoning_content"] = next(it)
    return out


def rewrite_episode(
    row: dict[str, Any],
    rewriter: Rewriter,
    count_tokens: Callable[[str], int],
    retries: int = 5,
    per_turn: bool = False,
) -> dict[str, Any]:
    """One episode with brief reasoning; raises after `retries` failed replies (caller drops the episode)."""
    assistant = [m for m in row["messages"] if m["role"] == "assistant"]
    final_args = _tool_call(assistant[-1])[1]
    level = str(final_args.get("level", "")) or None
    prompt = render_prompt(row)
    last: Exception | None = None
    if per_turn:  # one call per turn, so a note can never see the answer to its own question
        notes: list[str] = []
        for k in range(len(assistant)):
            for attempt in range(retries):  # a bad note is redone alone, earlier notes are kept
                try:
                    # the original thinking can carry hindsight (age, later answers): drop it after two misses
                    raw = rewriter(render_turn_prompt(row, k, with_original=attempt < 2), 0.2 + 0.2 * attempt)
                    note = (
                        re.sub(r"^\s*(?:Turn\s+\d+\s*:\s*)?", "", raw).strip().strip("<>").replace("\n", " ")
                    )
                    check_note(note, k == len(assistant) - 1, level, count_tokens)
                    if leaked := unseen_numbers(row, [*notes, note]):
                        raise ValueError(f"notes cite numbers not yet said: {leaked}")
                    notes.append(note)
                    break
                except Exception as e:
                    last = e
                    time.sleep((10.0 if "429" in str(e) else 0.5) * (attempt + 1))
            else:
                raise RuntimeError(f"{row.get('case_id')} turn {k}: {last}")
        return apply_notes(row, notes)
    for attempt in range(retries):
        try:
            notes = parse_notes(rewriter(prompt, 0.2 + 0.2 * attempt), len(assistant))
            for i, note in enumerate(notes):
                check_note(note, i == len(notes) - 1, level, count_tokens)
            if leaked := unseen_numbers(row, notes):
                raise ValueError(f"notes cite numbers not yet said: {leaked}")
            return apply_notes(row, notes)
        except Exception as e:
            last = e
            time.sleep((10.0 if "429" in str(e) else 0.5) * (attempt + 1))
    raise RuntimeError(f"{row.get('case_id')}: {last}")


def nvidia_rewriter(model: str, min_interval: float = 2.0) -> Rewriter:
    """Free NVIDIA-hosted OpenAI-compatible endpoint (about 40 requests/min), thinking off.

    A shared clock spaces requests `min_interval` seconds apart across all worker threads, because the free
    tier answers 429 above its rate limit.
    """
    import threading

    from openai import OpenAI, RateLimitError

    lock = threading.Lock()
    next_slot = [0.0]

    client = OpenAI(
        base_url="https://integrate.api.nvidia.com/v1",
        api_key=os.environ["NVIDIA_API_KEY"],
        timeout=90,
        max_retries=0,
    )

    def run(prompt: str, temperature: float) -> str:
        with lock:
            wait = next_slot[0] - time.monotonic()
            next_slot[0] = max(next_slot[0], time.monotonic()) + min_interval
        if wait > 0:
            time.sleep(wait)
        delay = 20.0
        for _ in range(12):  # about an hour of patience before the episode retry logic takes over
            try:
                r = client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=temperature,
                    max_tokens=3000,
                    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
                )
                return r.choices[0].message.content or ""
            except RateLimitError:
                time.sleep(delay)
                delay = min(delay * 1.6, 300.0)
        raise RuntimeError("rate limited for about an hour")

    return run


def cached_rewriter(inner: Rewriter, path: Path) -> Rewriter:
    """Remember every reply on disk, keyed by prompt and temperature, so a rerun repeats no finished call."""
    import threading

    lock = threading.Lock()
    memo: dict[str, str] = {}
    if path.exists():
        for line in path.read_text().splitlines():
            rec = json.loads(line)
            memo[rec["k"]] = rec["v"]

    def run(prompt: str, temperature: float) -> str:
        k = hashlib.sha1(f"{temperature}\n{prompt}".encode()).hexdigest()
        if k in memo:
            return memo[k]
        reply = inner(prompt, temperature)
        with lock:
            memo[k] = reply
            with path.open("a") as f:
                f.write(json.dumps({"k": k, "v": reply}) + "\n")
        return reply

    return run


def _no_model(prompt: str, temperature: float) -> str:
    raise RuntimeError("cache-only: episode not in the cache")


def episode_key(row: dict[str, Any]) -> str:
    return hashlib.sha1(json.dumps(row["messages"], sort_keys=True).encode()).hexdigest()[:16]


def convert_file(
    src: Path,
    out: Path,
    rewriter: Rewriter,
    count_tokens: Callable[[str], int],
    workers: int = 4,
    limit: int | None = None,
    retries: int = 5,
    per_turn: bool = False,
    shard: tuple[int, int] = (0, 1),
) -> dict[str, int]:
    """Rewrite every episode of `src` into `out`. A `.cache.jsonl` beside `out` lets a rerun resume."""
    rows = [json.loads(line) for line in src.read_text().splitlines() if line.strip()][:limit]
    rows = rows[shard[0] :: shard[1]]
    cache_path = out.with_suffix(".cache.jsonl")
    cache: dict[str, dict[str, Any]] = {}
    if cache_path.exists():
        for line in cache_path.read_text().splitlines():
            rec = json.loads(line)
            cache[rec["key"]] = rec["row"]

    def work(row: dict[str, Any]) -> tuple[str, dict[str, Any] | None]:
        key = episode_key(row)
        if key in cache:
            cached_notes = [
                m["reasoning_content"] for m in cache[key]["messages"] if m["role"] == "assistant"
            ]
            if not unseen_numbers(row, cached_notes):
                return key, cache[key]
        try:
            new = rewrite_episode(row, rewriter, count_tokens, retries, per_turn)
        except RuntimeError as e:
            print("dropped:", e)
            return key, None
        with cache_path.open("a") as f:
            f.write(json.dumps({"key": key, "row": new}) + "\n")
        return key, new

    out.parent.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(workers) as pool:
        results = list(pool.map(work, rows))
    kept = [r for _, r in results if r is not None]
    out.write_text("".join(json.dumps(r) + "\n" for r in kept))
    return {"in": len(rows), "kept": len(kept), "dropped": len(rows) - len(kept)}


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("src", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default="nvidia/nemotron-3.5-lightning-30b-a3b")
    ap.add_argument("--tokenizer", default="Qwen/Qwen3.5-2B")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--min-interval", type=float, default=2.0, help="seconds between requests")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--shard", default="0/1", help="K/N: handle episodes K, K+N, ... only")
    ap.add_argument("--per-turn", action="store_true", help="one call per turn: no hindsight leakage")
    ap.add_argument(
        "--cache-only", action="store_true", help="keep only episodes already in the cache; call no model"
    )
    args = ap.parse_args(argv)

    import transformers
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.tokenizer)

    def count(s: str) -> int:
        return len(tok(s, add_special_tokens=False)["input_ids"])

    rewriter = (
        cached_rewriter(
            nvidia_rewriter(args.model, args.min_interval), args.out.with_suffix(".replies.jsonl")
        )
        if not args.cache_only
        else _no_model
    )
    stats = convert_file(
        args.src,
        args.out,
        rewriter,
        count,
        args.workers,
        args.limit,
        retries=1 if args.cache_only else 5,
        per_turn=args.per_turn,
        shard=(int(args.shard.split("/")[0]), int(args.shard.split("/")[1])),
    )
    meta = {
        "source": str(args.src),
        "rewriter_model": args.model,
        "tokenizer": args.tokenizer,
        "transformers": transformers.__version__,
        "vllm": None,  # hosted endpoint, no local vLLM involved
        "per_turn": args.per_turn,
        "tool_choice": "not used: the rewriter only writes text notes",
        **stats,
    }
    args.out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
