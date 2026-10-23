from pathlib import Path

from triage_gym.sft_data import Episode, build_rows, episodes_from_logs, is_good, split_by_case, to_tool_calls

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
