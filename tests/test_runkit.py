"""Offline tests for the run scripts' plumbing: config, run folder backup, server commands, dev evaluation."""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fakes import fake_complete

from triage_gym.core.cases import Case, load_cases
from triage_gym.training.runkit import data, servers
from triage_gym.training.runkit.config import RunConfig, load_config
from triage_gym.training.runkit.policy_eval import run_episode, split_dev, stratified_sample, summarise
from triage_gym.training.runkit.run import Run, last_checkpoint

ROOT = Path(__file__).resolve().parents[1]


class FakeHub:
    def __init__(self, fail: bool = False) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.fail = fail

    def create_repo(self, repo_id: str, **kw: Any) -> None:
        self.calls.append(("create_repo", {"repo_id": repo_id, **kw}))

    def upload_file(self, **kw: Any) -> None:
        self.calls.append(("upload_file", kw))

    def upload_folder(self, **kw: Any) -> None:
        if self.fail:
            raise ConnectionError("offline")
        self.calls.append(("upload_folder", kw))


def make_cfg(tmp_path: Path, **kw: Any) -> RunConfig:
    return RunConfig(runs_dir=str(tmp_path / "runs"), **kw)


# --- config


def test_smoke_and_overrides(tmp_path: Path) -> None:
    f = tmp_path / "c.yaml"
    f.write_text("steps: 60\nmodel: Qwen/Qwen3-1.7B\n")
    cfg = load_config(f, ["steps=7", "hf_repo=null"], smoke=True)
    assert cfg.steps == 7 and cfg.hf_repo is None  # override beats smoke beats file
    assert cfg.eval_every == 1 and cfg.sft_max_steps == 4


def test_unknown_key_is_rejected() -> None:
    with pytest.raises(ValueError):
        load_config(None, ["stepz=3"])


def test_shipped_configs_load() -> None:
    for name in ("run-kaggle-t4x2.yaml", "run-kaggle-t4x2-grpo-nothink.yaml", "run-local-5080.yaml"):
        cfg = load_config(ROOT / "configs" / name)
        assert cfg.model and cfg.dtype in ("float16", "bfloat16")
    assert load_config(ROOT / "configs" / "run-kaggle-t4x2.yaml").dtype == "float16"


# --- run folder


def test_backup_uploads_folder_and_skips_mlflow_db(tmp_path: Path) -> None:
    hub = FakeHub()
    run = Run(make_cfg(tmp_path), "20261124-080000", hub=hub)
    (run.out / "sft").mkdir()
    assert run.backup("start", strict=True)
    kind, kw = hub.calls[-1]
    assert kind == "upload_folder" and kw["path_in_repo"] == "kaggle-runs/20261124-080000"
    assert "mlflow.db" in kw["ignore_patterns"] and (run.out / "RUN_INFO.json").exists()


def test_backup_failure_warns_unless_strict(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = Run(make_cfg(tmp_path), "r1", hub=FakeHub(fail=True))
    assert run.backup("x") is False
    assert "WARNING" in capsys.readouterr().out
    with pytest.raises(ConnectionError):
        run.backup("x", strict=True)


def test_no_token_fails_a_real_run_but_not_a_smoke_run(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        Run(make_cfg(tmp_path), "r1").check_backup()
    Run(make_cfg(tmp_path), "r2", smoke=True).check_backup()  # only warns


def test_latest_run_is_remembered(tmp_path: Path) -> None:
    cfg = make_cfg(tmp_path, hf_repo=None)
    first = Run.open(cfg, None)
    assert Run.open(cfg, "latest").run_id == first.run_id
    assert Run.open(cfg, "latest-or-new").run_id == first.run_id


def test_last_checkpoint_picks_highest_step(tmp_path: Path) -> None:
    for n in (5, 10, 100):
        (tmp_path / f"checkpoint-{n}").mkdir()
    (tmp_path / "checkpoint-best").mkdir()
    assert last_checkpoint(tmp_path) == str(tmp_path / "checkpoint-100")
    assert last_checkpoint(tmp_path / "missing") is None


def test_time_budget_is_per_session(tmp_path: Path) -> None:
    run = Run(make_cfg(tmp_path, time_budget_h=1.0), "r1")
    assert 3590 < run.budget_left() <= 3600
    (Path(run.cfg.runs_dir) / "SESSION_START").write_text("0")  # a session that started long ago
    assert run.budget_left() < 0


# --- servers


def test_server_commands(tmp_path: Path) -> None:
    cfg = make_cfg(tmp_path, sim_url="http://localhost:9001/v1")
    sim = servers.build_command(cfg, "sim")
    assert sim[sim.index("--port") + 1] == "9001" and '"enable_thinking": false' in sim[-1]
    pol = servers.build_command(cfg, "policy")
    assert "--enable-lora" in pol and pol[pol.index("--served-model-name") + 1] == "base"
    assert servers.build_command(cfg, "sim", host="0.0.0.0")[sim.index("--host") + 1] == "0.0.0.0"
    with pytest.raises(ValueError):
        servers.build_command(cfg, "nope")


def test_locality_and_gpu_choice(tmp_path: Path) -> None:
    assert servers.is_local("http://localhost:8001/v1") and not servers.is_local("http://192.168.1.5:8001/v1")
    assert servers.server_env(make_cfg(tmp_path, server_gpu=1))["CUDA_VISIBLE_DEVICES"] == "1"
    assert (
        servers.server_env(make_cfg(tmp_path, server_gpu=None, trainer_gpu=0))["CUDA_VISIBLE_DEVICES"] == "0"
    )


# --- data


def test_sft_files_found_loose_and_split(tmp_path: Path) -> None:
    src = tmp_path / "input" / "ds"
    src.mkdir(parents=True)
    ep = {"case_id": "a", "messages": [], "tools": []}
    for name in ("sft-mtmed.train.jsonl", "sft-mtmed.val.jsonl"):
        (src / name).write_text(json.dumps({**ep, "case_id": name}) + "\n")
    (src / "sft-think.jsonl").write_text(
        "\n".join(json.dumps({**ep, "case_id": f"c{i}"}) for i in range(200))
    )
    cfg = make_cfg(tmp_path, sft_data_dirs=[str(tmp_path / "input")])
    files = data.find_sft_files(cfg, tmp_path / "sft-data")
    train, val = data.sft_splits(cfg, files, smoke=False)
    assert len(train) + len(val) == 202 and 1 <= len(val) - 1 < 30  # about 5% of the synthetic cases
    assert all(not data.in_validation(r["case_id"]) for r in train if r["case_id"].startswith("c"))
    with pytest.raises(SystemExit):
        data.find_sft_files(make_cfg(tmp_path, sft_data_dirs=[str(tmp_path / "empty")]), tmp_path / "x")


def test_heldout_is_refused(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        data.load_split(make_cfg(tmp_path), "heldout")


# --- dev evaluation


def dev_cases() -> list[Case]:
    return load_cases(ROOT / "cases" / "dev")


def test_stratified_sample_is_even_and_stable() -> None:
    cases = dev_cases()
    a, b = stratified_sample(cases, 8, seed=0), stratified_sample(cases, 8, seed=0)
    assert [c.id for c in a] == [c.id for c in b] and len(a) == 8
    assert len({c.disposition for c in a}) >= 2


def test_early_and_final_slices_are_disjoint() -> None:
    early, final = split_dev(dev_cases(), 10, 20)
    assert not {c.id for c in early} & {c.id for c in final}


class FakePolicy:
    """Asks one question, then decides `urgent`."""

    def __init__(self) -> None:
        self.n = 0
        self.finish = "tool_calls"
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kw: Any) -> Any:
        self.n += 1
        name, args = ("ask", {"question": "any other symptoms?"}) if self.n == 1 else (
            "dispose", {"level": "urgent", "advice": "see someone today"},
        )  # fmt: skip
        call = SimpleNamespace(
            id=f"c{self.n}", function=SimpleNamespace(name=name, arguments=json.dumps(args)),
            model_dump=lambda: {"id": f"c{self.n}", "type": "function"},
        )  # fmt: skip
        msg = SimpleNamespace(content="", tool_calls=[call])
        return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason=self.finish)])


def test_run_episode_plays_ask_then_dispose() -> None:
    case = dev_cases()[0]
    row = run_episode(FakePolicy(), "base", case, fake_complete)
    assert row["given"] == "urgent" and row["questions"] == 1 and row["case"] == case.id


def test_summarise() -> None:
    rows = [
        {"reward": 1.0, "error": "correct", "red_flag_recall": 1.0, "questions": 2},
        {"reward": -1.0, "error": "under", "red_flag_recall": 0.0, "questions": 4},
    ]
    s = summarise(rows)
    assert s["reward"] == 0.0 and s["correct"] == 0.5 and s["under"] == 0.5 and s["questions"] == 3.0


def test_transcripts_are_kept_out_of_eval_json_and_saved_as_jsonl(tmp_path: Path) -> None:
    from triage_gym.training.runkit.policy_eval import save_transcripts, without_transcripts

    case = dev_cases()[0]
    row = run_episode(FakePolicy(), "base", case, fake_complete)
    assert row["transcript"][0]["role"] == "user" and row["transcript"][-1]["role"] == "tool"
    assert row["truncated"] is False
    assert "transcript" not in without_transcripts([row])[0]
    out = tmp_path / "t" / "x.jsonl"
    save_transcripts(out, [row, row, row], "step5", limit=2)
    lines = [json.loads(line) for line in out.read_text().splitlines()]
    assert len(lines) == 2 and lines[0]["tag"] == "step5" and lines[0]["case"] == case.id


def test_load_adapter_replaces_one_of_the_same_name(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import urllib.error

    calls: list[str] = []

    def fake_post(base_url: str, path: str, body: dict[str, str]) -> None:
        calls.append(path)
        if path == "/unload_lora_adapter":
            raise urllib.error.HTTPError(base_url, 404, "not loaded", None, None)  # type: ignore[arg-type]

    monkeypatch.setattr(servers, "_post", fake_post)
    servers.load_adapter(make_cfg(tmp_path), "sft", str(tmp_path))
    assert calls == ["/unload_lora_adapter", "/load_lora_adapter"]


def test_run_episode_flags_a_reply_cut_off_by_the_token_cap() -> None:
    policy = FakePolicy()
    policy.finish = "length"
    case = dev_cases()[0]
    row = run_episode(policy, "base", case, fake_complete, max_tokens=64)
    assert row["truncated"] is True


def test_missing_sft_file_comes_from_the_hub(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import huggingface_hub

    for name in ("sft-mtmed.train.jsonl", "sft-mtmed.val.jsonl"):
        (tmp_path / "in").mkdir(exist_ok=True)
        (tmp_path / "in" / name).write_text("{}\n")
    (tmp_path / "hub.jsonl").write_text("{}\n")
    asked: list[str] = []

    def fake(repo: str, path: str, **kw: object) -> str:
        asked.append(path)
        return str(tmp_path / "hub.jsonl")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake)
    cfg = make_cfg(
        tmp_path, sft_data_dirs=[str(tmp_path / "in")], sft_hub_files={"sft-think.jsonl": "current/x.jsonl"}
    )
    files = data.find_sft_files(cfg, tmp_path / "sft-data")
    assert asked == ["current/x.jsonl"] and files["sft-think.jsonl"].exists()


def test_sim_backend_anthropic_skips_local_sim_server_and_needs_a_credential(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = make_cfg(tmp_path, sim_backend="anthropic")
    assert servers.sim_roles(cfg, ["sim", "policy"]) == ["policy"]
    assert servers.sim_roles(make_cfg(tmp_path), ["sim", "policy"]) == ["sim", "policy"]
    for k in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"):
        monkeypatch.delenv(k, raising=False)
    with pytest.raises(SystemExit, match="ANTHROPIC_API_KEY"):
        servers.make_complete(cfg)
    with pytest.raises(SystemExit, match="unknown sim_backend"):
        servers.make_complete(make_cfg(tmp_path, sim_backend="nope"))


def test_claude_complete_sends_no_sampling_params_and_joins_text_blocks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys

    seen: dict[str, Any] = {}

    class FakeMessages:
        def create(self, **kw: Any) -> Any:
            seen.update(kw)
            blocks = [SimpleNamespace(type="thinking"), SimpleNamespace(type="text", text="No fever.")]
            return SimpleNamespace(content=blocks, usage=SimpleNamespace(input_tokens=10, output_tokens=3))

    fake = SimpleNamespace(Anthropic=lambda **kw: SimpleNamespace(messages=FakeMessages()))
    monkeypatch.setitem(sys.modules, "anthropic", fake)
    before = dict(servers.CLAUDE_CALLS)
    complete = servers.claude_complete("claude-haiku-5-5", concurrency=2)
    assert complete("Do you have a fever?", 0.7, 80) == "No fever."
    assert "temperature" not in seen and seen["max_tokens"] == 512 and seen["model"] == "claude-haiku-5-5"
    assert servers.CLAUDE_CALLS["calls"] == before["calls"] + 1


def test_claude_retries_rate_limits_then_gives_up(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import sys

    class RateLimited(Exception):
        status_code = 429
        response = SimpleNamespace(
            headers={"retry-after": "3", "anthropic-ratelimit-requests-remaining": "0"}
        )

    calls = {"n": 0, "fail_first": 2}

    class FakeMessages:
        def create(self, **kw: Any) -> Any:
            calls["n"] += 1
            if calls["n"] <= calls["fail_first"]:
                raise RateLimited("slow down")
            return SimpleNamespace(
                content=[SimpleNamespace(type="text", text="ok")],
                usage=SimpleNamespace(input_tokens=1, output_tokens=1),
            )

    fake = SimpleNamespace(Anthropic=lambda **kw: SimpleNamespace(messages=FakeMessages()))
    monkeypatch.setitem(sys.modules, "anthropic", fake)
    waits: list[float] = []
    complete = servers.claude_complete("m", concurrency=1, max_retries=3, sleep=waits.append)
    assert complete("q", 0.0, 10) == "ok" and calls["n"] == 3
    assert len(waits) == 2 and all(3.0 <= w <= 3.75 for w in waits)  # retry-after honoured, plus jitter
    assert capsys.readouterr().out.count("first rate-limit response") == 1  # headers are logged once
    calls.update(n=0, fail_first=99)
    with pytest.raises(servers.ClaudeUnavailable):
        complete("q", 0.0, 10)


def test_openai_backend_skips_sim_server_needs_key_and_never_forces_tools(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys

    cfg = make_cfg(tmp_path, sim_backend="openai", sim_openai_key_env="FAKE_SIM_KEY")
    assert servers.sim_roles(cfg, ["sim", "policy"]) == ["policy"]
    monkeypatch.delenv("FAKE_SIM_KEY", raising=False)
    with pytest.raises(SystemExit, match="FAKE_SIM_KEY"):
        servers.make_complete(cfg)

    class Busy(Exception):
        status_code = 429
        response = SimpleNamespace(headers={})

    seen: list[dict[str, Any]] = []

    class FakeCompletions:
        def create(self, **kw: Any) -> Any:
            seen.append(kw)
            if len(seen) == 1:
                raise Busy("slow down")
            msg = SimpleNamespace(content="No fever.")
            return SimpleNamespace(
                choices=[SimpleNamespace(message=msg)],
                usage=SimpleNamespace(prompt_tokens=5, completion_tokens=2),
            )

    fake = SimpleNamespace(
        OpenAI=lambda **kw: SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
    )
    monkeypatch.setitem(sys.modules, "openai", fake)
    waits: list[float] = []
    complete = servers.openai_complete("http://x/v1", "m", "k", max_retries=2, sleep=waits.append)
    assert complete("Fever?", 0.7, 80) == "No fever." and len(seen) == 2 and len(waits) == 1
    assert "tool_choice" not in seen[1] and seen[1]["extra_body"] == {
        "chat_template_kwargs": {"enable_thinking": False}
    }
    paced: list[float] = []
    complete = servers.openai_complete(
        "http://x/v1", "m", "k", max_rpm=30, sleep=paced.append, clock=lambda: 0.0
    )
    complete("a", 0.7, 10)
    complete("b", 0.7, 10)
    assert paced == [2.0]  # second call waits one 60/30 s slot


def test_retry_delay_backs_off_and_caps() -> None:
    assert servers.retry_delay(0, None, 0.0) == 2.0 and servers.retry_delay(3, None, 0.0) == 16.0
    assert servers.retry_delay(10, None, 0.0) == 60.0
    assert servers.retry_delay(0, "7", 1.0) == 8.75


def test_evaluate_skips_unavailable_episodes_but_not_many(monkeypatch: pytest.MonkeyPatch) -> None:
    from triage_gym.training.runkit import policy_eval

    cases = [SimpleNamespace(id=f"c{i}") for i in range(10)]

    def fake_run(policy: Any, model: str, c: Any, complete: Any, **kw: Any) -> dict[str, Any]:
        if c.id in bad:
            raise servers.ClaudeUnavailable("rate limited")
        return {"reward": 1.0}

    monkeypatch.setattr(policy_eval, "run_episode", fake_run)
    bad = {"c0"}
    assert len(policy_eval.evaluate(None, "m", cases, None, max_failed=0.1)) == 9  # type: ignore[arg-type]
    bad = {"c0", "c1"}
    with pytest.raises(RuntimeError):
        policy_eval.evaluate(None, "m", cases, None, max_failed=0.1)  # type: ignore[arg-type]


def test_rl_entry_dispatches_to_shared_stages(monkeypatch: pytest.MonkeyPatch) -> None:
    """`rl.py --config` runs the runkit stages (all, or one with --stage); a bare path is the old path."""
    from triage_gym.training import rl
    from triage_gym.training.runkit import cli

    seen: list[tuple[str, list[str], list[str]]] = []

    def fake_pipeline(doc: str, launch: object, argv: list[str]) -> int:
        seen.append(("all", launch("grpo"), argv))  # type: ignore[operator]
        return 0

    def fake_stage(name: str, doc: str, argv: list[str]) -> int:
        seen.append((name, [], argv))
        return 0

    monkeypatch.setattr(cli, "pipeline", fake_pipeline)
    monkeypatch.setattr(cli, "run_stage", fake_stage)
    assert rl.main(["--config", "c.yaml", "--smoke"]) == 0
    assert rl.main(["--stage", "sft", "--config", "c.yaml"]) == 0
    assert seen[0][0] == "all" and seen[0][1][-3:] == ["triage_gym.training.rl", "--stage", "grpo"]
    assert seen[0][2] == ["--config", "c.yaml", "--smoke"]
    assert seen[1] == ("sft", [], ["--config", "c.yaml"])


def test_closing_turn_added_once_after_dispose() -> None:
    ep: dict[str, Any] = {
        "messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "", "tool_calls": []},
            {"role": "tool", "name": "dispose", "content": "Decision recorded."},
        ]
    }
    done = data.add_closing_turn(ep)
    assert done["messages"][-1] == {"role": "assistant", "content": data.CLOSING_TURN}
    assert len(ep["messages"]) == 3  # the input is not changed
    assert data.add_closing_turn(done) is done  # already ends in an assistant turn
    ask = {"messages": [{"role": "tool", "name": "ask", "content": "x"}]}
    assert data.add_closing_turn(ask) is ask


def test_case_se_counts_repeats_of_a_case_once() -> None:
    from triage_gym.training.runkit.policy_eval import case_se

    rows = [{"case": "a", "reward": 1.0}, {"case": "a", "reward": 1.0}, {"case": "b", "reward": -1.0}]
    # case means are 1 and -1: mean 0, sample variance 2, se = sqrt(2 / 2) = 1 (not 0.58 from the three rows)
    assert case_se(rows) == 1.0
