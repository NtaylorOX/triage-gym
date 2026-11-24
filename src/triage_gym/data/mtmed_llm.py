"""LLM labeller for `mtmed.py`, over the NVIDIA OpenAI-compatible API (free tier, ~40 requests/min)."""

from __future__ import annotations

import os
import time

from openai import OpenAI

from triage_gym.data.mtmed import Dialogue, Label, Labeller, parse_label, render_prompt


def nvidia_labeller(model: str, retries: int = 3, pause: float = 2.0) -> Labeller:
    client = OpenAI(base_url="https://integrate.api.nvidia.com/v1", api_key=os.environ["NVIDIA_API_KEY"])

    def label(d: Dialogue) -> Label:
        last: Exception | None = None
        for attempt in range(retries):
            try:
                r = client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": render_prompt(d)}],
                    temperature=0.2,
                    max_tokens=3000,
                    extra_body={
                        "chat_template_kwargs": {"enable_thinking": False}
                    },  # thinking ate the whole budget
                )
                return parse_label(r.choices[0].message.content or "", len(d.turns))
            except Exception as e:
                last = e
                time.sleep(pause * (attempt + 1))
        raise RuntimeError(f"labelling failed after {retries} tries: {last}")

    return label
