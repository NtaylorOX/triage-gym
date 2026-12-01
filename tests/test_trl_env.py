import inspect
import json
from pathlib import Path

from fakes import fake_complete

from triage_gym.core.cases import Case
from triage_gym.core.scoring import FORMAT_FAILURE
from triage_gym.envs.trl_env import build_rl_rows, make_env_class, reward_func, rollout_logging_reward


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


def test_question_budget_is_per_row_and_in_the_prompt(chest_pain: Case) -> None:
    rows = build_rl_rows([chest_pain] * 20, question_budget=(4, 10), seed=3)
    limits = [r["max_questions"] for r in rows]
    assert min(limits) >= 4 and max(limits) <= 10 and len(set(limits)) > 1
    assert limits == [
        r["max_questions"] for r in build_rl_rows([chest_pain] * 20, question_budget=(4, 10), seed=3)
    ]
    assert str(limits[0]) in rows[0]["prompt"][0]["content"]


def test_reminder_counts_down(chest_pain: Case) -> None:
    row = build_rl_rows([chest_pain], max_questions=3, remind=True)[0]
    env = make_env_class([chest_pain], fake_complete)()
    env.reset(**{k: v for k, v in row.items() if k != "prompt"})
    assert env.ask("Does the pain spread anywhere?").endswith("[Questions left: 2]")
    plain = build_rl_rows([chest_pain], max_questions=3)[0]
    env.reset(**{k: v for k, v in plain.items() if k != "prompt"})
    assert "Questions left" not in env.ask("Does the pain spread anywhere?")


def test_rollout_log_flags_truncated(chest_pain: Case, tmp_path: Path) -> None:
    row = build_rl_rows([chest_pain])[0]
    env = make_env_class([chest_pain], fake_complete)()
    env.reset(**{k: v for k, v in row.items() if k != "prompt"})
    log = tmp_path / "t" / "grpo-train.jsonl"
    fn = rollout_logging_reward(log, max_completion=100, every=1)
    assert fn([env, env], completion_ids=[[0] * 100, [0] * 7], completions=["a", "b"]) == [env.reward] * 2
    rows = [json.loads(x) for x in log.read_text().splitlines()]
    assert [r["truncated"] for r in rows] == [True, False]
    off = rollout_logging_reward(tmp_path / "none.jsonl", 100)
    assert off([env]) == [env.reward] and not (tmp_path / "none.jsonl").exists()
