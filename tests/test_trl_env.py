import inspect

from fakes import fake_complete

from triage_gym.core.cases import Case
from triage_gym.core.scoring import FORMAT_FAILURE
from triage_gym.envs.trl_env import build_rl_rows, make_env_class, reward_func


def test_only_expected_public_methods(chest_pain: Case) -> None:
    env = make_env_class([chest_pain], fake_complete)()
    public = {n for n, _ in inspect.getmembers(env, inspect.ismethod) if not n.startswith("_")}
    assert public == {"reset", "ask", "dispose"}  # TRL exposes every other public method as a tool


def test_tools_have_docstring_args(chest_pain: Case) -> None:
    env = make_env_class([chest_pain], fake_complete)()
    for name in ("ask", "dispose"):
        assert "Args:" in (inspect.getdoc(getattr(env, name)) or "")


def test_reward_follows_episode(chest_pain: Case) -> None:
    row = build_rl_rows([chest_pain])[0]
    env = make_env_class([chest_pain], fake_complete)()
    assert env.reset(**{k: v for k, v in row.items() if k != "prompt"}) is None
    assert env.reward == FORMAT_FAILURE  # no decision yet
    assert "left arm" in env.ask("Does the pain spread anywhere?")
    env.dispose("emergency", "Call 999")
    assert reward_func([env]) == [env.reward]
    assert env.reward > 1.0


def test_rows_carry_reset_columns(chest_pain: Case) -> None:
    rows = build_rl_rows([chest_pain], personas=["plain", "terse"], pressures=["none", "reassure"])
    assert len(rows) == 4
    assert {"case_id", "persona", "pressure", "prompt"} <= set(rows[0])
    assert rows[0]["prompt"][0]["role"] == "system"
