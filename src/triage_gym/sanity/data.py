"""GSM8K from the Hub (`openai/gsm8k`, MIT licence per its dataset card, unverified here)."""

from __future__ import annotations

import random

from triage_gym.sanity.math_env import gold_from_solution


def load_problems(split: str, n: int | None = None, seed: int = 0, offset: int = 0) -> list[dict[str, str]]:
    """Problems with ids `<split>-<index>`. `n` takes that many after a seeded shuffle, skipping `offset`."""
    from datasets import load_dataset

    ds = load_dataset("openai/gsm8k", "main", split=split)
    idx = list(range(len(ds)))
    random.Random(seed).shuffle(idx)
    idx = idx[offset : offset + n] if n is not None else idx
    return [
        {"id": f"{split}-{i}", "question": ds[i]["question"], "answer": gold_from_solution(ds[i]["answer"])}
        for i in idx
    ]
