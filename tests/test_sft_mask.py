import json
from pathlib import Path

import pytest

from triage_gym.data.sft_mask import tokenize_episode


class FakeTok:
    """A tiny chat template: `<role>text</>` blocks, one token per character."""

    def apply_chat_template(self, conv, tools=None, tokenize=False, add_generation_prompt=False):  # type: ignore[no-untyped-def]
        s = "".join(f"<{m['role']}>{m['content'] or m.get('tool_calls', '')}</>" for m in conv)
        return s + ("<assistant>" if add_generation_prompt else "")

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):  # type: ignore[no-untyped-def]
        return {"input_ids": [ord(c) for c in text], "offset_mapping": [(i, i + 1) for i in range(len(text))]}


MSGS = [
    {"role": "system", "content": "sys"},
    {"role": "user", "content": "hi"},
    {"role": "assistant", "content": "ask?"},
    {"role": "tool", "content": "answer"},
    {"role": "assistant", "content": "done"},
]


def test_only_assistant_text_is_trained() -> None:
    out = tokenize_episode(FakeTok(), MSGS, None, 1000)
    assert out is not None
    trained = "".join(chr(t) for t in out["labels"] if t != -100)
    # the assistant text and its closing tag, but not the system, user or tool turns
    assert trained == "ask?</>done</>"


def test_too_long_is_dropped() -> None:
    assert tokenize_episode(FakeTok(), MSGS, None, 5) is None


@pytest.mark.api  # downloads the Qwen3 tokenizer
def test_qwen3_template_is_prefix_consistent_on_a_real_episode() -> None:
    from transformers import AutoTokenizer

    path = Path("data/mtmed/sft-mtmed.val.jsonl")
    if not path.exists():
        pytest.skip("no local MTMedDialog data")
    row = json.loads(path.read_text().splitlines()[0])
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B")
    out = tokenize_episode(tok, row["messages"], row["tools"], 8192)
    assert out is not None and any(label != -100 for label in out["labels"])
