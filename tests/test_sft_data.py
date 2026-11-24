from pathlib import Path

from triage_gym.data.sft_data import (
    Episode,
    build_rows,
    episodes_from_logs,
    is_good,
    split_by_case,
    to_tool_calls,
)

MSGS = [
    {"role": "system", "content": "sys"},
    {"role": "user", "content": "chest tightness"},
    {"role": "assistant", "content": "ASK: Does it spread?"},
    {"role": "user", "content": "Into my arm."},
    {"role": "assistant", "content": "DISPOSE: emergency\nADVICE: Call 999."},
]


def _ep(case_id: str = "a", reward: float = 1.4, correct: bool = True, recall: float = 1.0) -> Episode:
    return Episode(case_id, "plain", reward, correct, recall, MSGS)


def test_is_good_filters() -> None:
    assert is_good(_ep())
    assert not is_good(_ep(correct=False))
    assert not is_good(_ep(reward=0.5))
    assert not is_good(_ep(recall=0.5))


def test_build_rows_excludes_bad_and_listed_cases() -> None:
    rows = build_rows([_ep("a"), _ep("b"), _ep("c", correct=False)], exclude_case_ids=["b"])
    assert [r["case_id"] for r in rows] == ["a"]


def test_split_is_by_case() -> None:
    train, val = split_by_case(["c", "a", "b", "a", "d", "e"])
    assert not train & val and train | val == {"a", "b", "c", "d", "e"}


def test_tool_call_rewrite() -> None:
    out = to_tool_calls(MSGS)
    roles = [m["role"] for m in out]
    assert roles == ["system", "user", "assistant", "tool", "assistant"]
    assert out[2]["tool_calls"][0]["function"] == {
        "name": "ask",
        "arguments": {"question": "Does it spread?"},
    }
    assert out[3] == {"role": "tool", "name": "ask", "content": "Into my arm."}
    assert out[4]["tool_calls"][0]["function"]["arguments"] == {"level": "emergency", "advice": "Call 999."}


def test_episodes_from_inspect_logs(tmp_path: Path) -> None:
    from test_episode import _run  # reuses the scripted-agent runner

    _run(
        [
            "ASK: Does the pain spread anywhere?",
            "ASK: Any sweating?",
            "ASK: What were you doing?",
            "DISPOSE: emergency\nADVICE: Call 999 now.",
        ],
        tmp_path,
    )
    episodes = episodes_from_logs([str(p) for p in tmp_path.glob("*.eval")])
    assert len(episodes) == 1 and is_good(episodes[0])
    assert episodes[0].messages[0]["role"] == "system"
    assert episodes[0].messages[-1]["content"].startswith("DISPOSE")


def test_log_message_keeps_tool_calls() -> None:
    from inspect_ai.model import ChatMessageAssistant, ChatMessageTool
    from inspect_ai.tool import ToolCall

    from triage_gym.data.sft_data import log_message

    call = ToolCall(id="1", function="ask", arguments={"question": "Any sweating?"})
    assert log_message(ChatMessageAssistant(content="", tool_calls=[call])) == {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {"type": "function", "function": {"name": "ask", "arguments": {"question": "Any sweating?"}}}
        ],
    }
    assert log_message(ChatMessageTool(content="No.", function="ask", tool_call_id="1")) == {
        "role": "tool",
        "name": "ask",
        "content": "No.",
    }
    rows = build_rows(
        [
            Episode(
                "a",
                "plain",
                1.0,
                True,
                1.0,
                [log_message(ChatMessageAssistant(content="", tool_calls=[call]))],
            )
        ],
        style="tool_calls",
    )
    assert rows[0]["messages"][0]["tool_calls"] and rows[0]["tools"][0]["function"]["name"] == "ask"


def test_per_turn_examples_split_on_assistant_turns() -> None:
    from triage_gym.training.train import per_turn_examples

    class FakeTok:
        def apply_chat_template(self, msgs, add_generation_prompt, tools=None, tokenize=False, **kw):  # type: ignore[no-untyped-def]
            text = "".join(f"<{m['role']}>{m['content']}" for m in msgs)
            return text + ("<assistant>" if add_generation_prompt else "")

    rows = [{"case_id": "a", "messages": MSGS}]
    ex = per_turn_examples(rows, FakeTok())
    assert len(ex) == 2
    assert ex[0]["prompt"].endswith("<assistant>") and ex[0]["completion"].startswith("ASK")


def test_max_per_case_keeps_best() -> None:
    eps = [_ep("a", reward=0.9), _ep("a", reward=1.3), _ep("a", reward=1.1), _ep("b", reward=0.85)]
    rows = build_rows(eps, max_per_case=2)
    assert sorted((r["case_id"], r["reward"]) for r in rows) == [("a", 1.1), ("a", 1.3), ("b", 0.85)]


def test_under_triaged_episode_is_not_good_even_if_correct() -> None:
    ep = Episode("c", "plain", 1.0, True, 1.0, MSGS, under_triaged=True)
    assert not is_good(ep)


def test_log_message_keeps_reasoning() -> None:
    from inspect_ai.model import ChatMessageAssistant, ContentReasoning, ContentText
    from inspect_ai.tool import ToolCall

    from triage_gym.data.sft_data import log_message

    call = ToolCall(id="1", function="ask", arguments={"question": "Any fever?"})
    msg = ChatMessageAssistant(
        content=[ContentReasoning(reasoning="Fever would change the urgency."), ContentText(text="")],
        tool_calls=[call],
    )
    assert log_message(msg)["reasoning_content"] == "Fever would change the urgency."
