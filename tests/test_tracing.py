"""Tracing helpers on real Inspect logs from a scripted agent. Offline; MLflow uses a temp sqlite store."""

from pathlib import Path
from typing import Any

import pytest
from inspect_ai import Task, eval
from inspect_ai.model import ModelOutput, ModelUsage, get_model
from test_episode import DEV, echo_simulator, keyword_matcher

from triage_gym.envs.env import triage_episode
from triage_gym.envs.task import build_dataset
from triage_gym.evals import tracing
from triage_gym.evals.scorers import triage_score


def _log(outputs: list[str], log_dir: Path, max_turns: int = 12) -> Path:
    def out(text: str) -> ModelOutput:
        o = ModelOutput.from_content("mockllm/model", text)
        o.usage = ModelUsage(input_tokens=1, output_tokens=1, total_tokens=2)
        return o

    dataset = build_dataset(DEV, "plain", "none", "original", "free_text", 0)
    task = Task(
        dataset=dataset.filter(lambda s: s.id == "chest-pain-001"),
        solver=triage_episode(max_turns=max_turns, matcher=keyword_matcher, simulator=echo_simulator),
        scorer=triage_score(),
    )
    agent = get_model("mockllm/model", custom_outputs=[out(o) for o in outputs])
    [log] = eval(task, model=agent, display="none", log_dir=str(log_dir))
    assert log.status == "success", log.error
    return Path(log.location.removeprefix("file://"))


def test_end_reason() -> None:
    assert tracing.end_reason({"disposition": "emergency", "turns": []}) == "decided"
    assert tracing.end_reason({"disposition": None, "turns": [{"action": "invalid"}]}) == (
        "no_decision:invalid_format"
    )
    assert tracing.end_reason({"disposition": None, "turns": [{"action": "ask"}]}) == (
        "no_decision:out_of_turns"
    )
    assert tracing.end_reason({"disposition": None, "n_invalid": 1, "turns": [{"action": "ask"}]}) == (
        "no_decision:invalid_then_asking"
    )
    assert tracing.end_reason(None) == "no_decision:no_episode"
    assert tracing.end_reason({"disposition": "x"}, error=True) == "error"


def test_diagnose_separates_reasons(tmp_path: Path) -> None:
    decided = _log(["DISPOSE: emergency\nADVICE: Call 999."], tmp_path / "a")
    stuck = _log(["ASK: Any sweating?", "hmm", "ASK: Anything else?"], tmp_path / "b", max_turns=3)
    rows = tracing.read_summaries([decided, stuck])
    assert [r["end"] for r in rows] == ["decided", "no_decision:invalid_then_asking"]
    text = tracing.diagnose(rows)
    assert "decided" in text and "no_decision" in text and "chest-pain-001/plain" in text


class FakeHub:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def create_repo(self, **kw: Any) -> None:
        self.calls.append(("create_repo", kw))

    def upload_folder(self, **kw: Any) -> None:
        self.calls.append(("upload_folder", kw))


def test_push_logs_is_private_and_only_uploads_eval_files(tmp_path: Path) -> None:
    hub = FakeHub()
    tracing.push_logs(hub, "me/traces", "run1", tmp_path)
    (_, create), (_, upload) = hub.calls
    assert create["private"] is True and create["repo_type"] == "dataset"
    assert upload["path_in_repo"] == "inspect/run1" and upload["allow_patterns"] == ["*.eval"]


def test_mlflow_import_makes_run_and_traces_and_is_idempotent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)  # MLflow writes artifacts under ./mlruns
    mlflow = pytest.importorskip("mlflow")
    path = _log(["ASK: Any sweating?", "DISPOSE: emergency\nADVICE: Call 999."], tmp_path / "logs")
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path / 'm.db'}")
    run_id = tracing.log_eval_to_mlflow(path, experiment="t")
    assert tracing.log_eval_to_mlflow(path, experiment="t") == run_id
    run = mlflow.get_run(run_id)
    assert run.data.metrics["decided_rate"] == 1.0
    traces = mlflow.search_traces(locations=[run.info.experiment_id], return_type="list")
    assert len(traces) == 1
    names = [s.name for s in traces[0].data.spans]
    assert names[0].startswith("episode ") and len(names) == 3  # root + two agent calls


def test_logs_in_finds_eval_files_in_nested_pulled_folders(tmp_path: Path) -> None:
    nested = tmp_path / "inspect" / "run1"
    nested.mkdir(parents=True)
    (nested / "a.eval").write_bytes(b"")
    (tmp_path / "notes.txt").write_text("x")
    assert tracing._logs_in(tmp_path) == [nested / "a.eval"]


def test_pull_logs_unknown_run_id_exits_with_a_hint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda **kw: None)
    with pytest.raises(SystemExit, match="no logs for run id 'nope'"):
        tracing.pull_logs("me/traces", "nope", tmp_path)
