import inspect

import pytest

from triage_gym.sanity.math_env import (
    build_rows,
    gold_from_solution,
    is_correct,
    make_env_class,
    parse_number,
    reward_func,
    safe_eval,
)


@pytest.mark.parametrize(
    ("expr", "value"),
    [("2+3*4", 14), ("(2+3)*4", 20), ("1,200/4", 300), ("2^3", 8), ("-5+2", -3), ("0.5*10", 5)],
)
def test_safe_eval(expr: str, value: float) -> None:
    assert safe_eval(expr) == value


@pytest.mark.parametrize("expr", ["", "__import__('os')", "2**99", "1/0", "abs(3)", "1 +"])
def test_safe_eval_rejects(expr: str) -> None:
    with pytest.raises(ValueError):
        safe_eval(expr)


def test_answer_matching() -> None:
    assert parse_number("The answer is $1,234.50.") == 1234.5
    assert is_correct("18", "18") and is_correct("18.0", "18") and is_correct("$18", "18")
    assert not is_correct("19", "18") and not is_correct("none", "18")
    assert gold_from_solution("blah\n#### 1,000") == "1000"


def test_only_expected_public_methods() -> None:
    env = make_env_class()()
    public = {n for n, _ in inspect.getmembers(env, inspect.ismethod) if not n.startswith("_")}
    assert public == {"reset", "calculate", "submit"}
    for name in ("calculate", "submit"):
        assert "Args:" in (inspect.getdoc(getattr(env, name)) or "")


def test_reward_flow() -> None:
    row = build_rows([{"id": "a", "question": "q", "answer": "14"}])[0]
    env = make_env_class(max_calls=2)()
    env.reset(**{k: v for k, v in row.items() if k != "prompt"})
    assert reward_func([env]) == [0.0]
    assert env.calculate("2+3*4") == "14"
    assert env.calculate("1/0").startswith("Error")
    assert "Too many" in env.calculate("1+1")
    env.submit("14")
    env.submit("99")  # second submission ignored
    assert env.reward == 1.0
    env.reset(**{k: v for k, v in row.items() if k != "prompt"})
    env.submit("13")
    assert env.reward == 0.1  # wrong but submitted: format reward only


def test_stop_turn_added_once() -> None:
    from triage_gym.sanity.math_env import STOP_REPLY
    from triage_gym.sanity.rft_data import with_stop_turn

    row = {
        "messages": [{"role": "user", "content": "q"}, {"role": "tool", "name": "submit", "content": "ok"}]
    }
    done = with_stop_turn(row)
    assert done["messages"][-1] == {"role": "assistant", "content": STOP_REPLY}
    assert with_stop_turn(done) == done
