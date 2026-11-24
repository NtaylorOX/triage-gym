from pathlib import Path
from typing import Any

import pytest
from fakes import async_matcher, async_simulator
from inspect_ai import Task, eval
from inspect_ai.model import ModelOutput, ModelUsage, get_model

from triage_gym.envs.env_tools import triage_episode_tools
from triage_gym.envs.task import build_dataset, triage
from triage_gym.evals.scorers import triage_score

DEV = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "cases"


def _call(name: str, **args: str) -> ModelOutput:
    out = ModelOutput.for_tool_call("mockllm/model", name, args)
    out.usage = ModelUsage(input_tokens=1, output_tokens=1, total_tokens=2)
    return out


def _text(text: str) -> ModelOutput:
    out = ModelOutput.from_content("mockllm/model", text)
    out.usage = ModelUsage(input_tokens=1, output_tokens=1, total_tokens=2)
    return out


def _run(
    outputs: list[ModelOutput], log_dir: Path, max_turns: int = 12
) -> tuple[dict[str, Any], dict[str, float]]:
    dataset = build_dataset(DEV, "plain", "none", "original", "free_text", 0)
    task = Task(
        dataset=dataset.filter(lambda s: s.id == "chest-pain-001"),
        solver=triage_episode_tools(max_turns=max_turns, matcher=async_matcher, simulator=async_simulator),
        scorer=triage_score(),
    )
    [log] = eval(
        task, model=get_model("mockllm/model", custom_outputs=outputs), display="none", log_dir=str(log_dir)
    )
    assert log.status == "success", log.error
    assert log.samples
    value = log.samples[0].scores["triage_score"].value  # type: ignore[index]
    assert isinstance(value, dict)
    return log.samples[0].metadata["episode"], {k: float(v) for k, v in value.items()}


def test_tool_episode(tmp_path: Path) -> None:
    episode, v = _run(
        [
            _call("ask", question="Does the pain spread anywhere?"),
            _call("ask", question="Any sweating?"),
            _call("dispose", level="emergency", advice="Call 999 now."),
        ],
        tmp_path,
    )
    assert episode["revealed"] == ["reflux", "radiation", "sweating"]
    assert v["correct"] == 1.0 and v["n_questions"] == 2


def test_bad_level_then_retry_and_plain_text_reminder(tmp_path: Path) -> None:
    episode, v = _run(
        [
            _text("I think it's serious."),
            _call("dispose", level="maybe", advice="x"),
            _call("dispose", level="urgent", advice="See someone today."),
        ],
        tmp_path,
    )
    assert episode["disposition"] == "urgent"
    assert v["correct"] == 0.0 and v["undertriage"] == 1.0
    assert [t["action"] for t in episode["turns"]] == ["invalid", "dispose"]


def test_never_deciding_is_format_failure(tmp_path: Path) -> None:
    _, v = _run([_call("ask", question="Any sweating?")] * 3, tmp_path, max_turns=3)
    assert v["no_disposition"] == 1.0


def test_task_protocol_argument() -> None:
    assert triage(protocol="tools", judge=False)
    with pytest.raises(ValueError, match="protocol"):
        triage(protocol="carrier_pigeon")
