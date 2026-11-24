"""Tokenise a tool-call SFT episode with a loss mask over the assistant turns only.

Each assistant turn is found by rendering the chat template twice: once up to the turn with the generation
prompt (the prefix the model sees) and once through the turn (prefix plus what the model must produce). The
tokens in between get `labels`; everything else is -100. Both renderings must be prefixes of the full episode.
That holds for Qwen3's template here because an episode has one user message and the rest are tool responses,
so no earlier thinking is stripped. A template that rewrites earlier turns fails loudly.
"""

from __future__ import annotations

from typing import Any


def tokenize_episode(
    tok: Any, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None, max_len: int
) -> dict[str, list[int]] | None:
    """`input_ids` and `labels` for one episode, or None if it is longer than `max_len` tokens."""
    full = tok.apply_chat_template(messages, tools=tools, tokenize=False)
    spans: list[tuple[int, int]] = []  # character spans of the assistant turns
    for i, m in enumerate(messages):
        if m["role"] != "assistant":
            continue
        start = tok.apply_chat_template(messages[:i], tools=tools, tokenize=False, add_generation_prompt=True)
        end = tok.apply_chat_template(messages[: i + 1], tools=tools, tokenize=False)
        if not (full.startswith(start) and full.startswith(end)):
            raise ValueError(f"chat template is not prefix-consistent at message {i}")
        spans.append((len(start), len(end)))
    enc = tok(full, add_special_tokens=False, return_offsets_mapping=True)
    ids: list[int] = enc["input_ids"]
    if len(ids) > max_len:
        return None
    labels = [-100] * len(ids)
    for k, (a, b) in enumerate(enc["offset_mapping"]):
        if any(s <= a and b <= e for s, e in spans):
            labels[k] = ids[k]
    return {"input_ids": ids, "labels": labels}
