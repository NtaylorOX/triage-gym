"""End-to-end episode with a scripted agent (Inspect mockllm) and fake matcher/simulator. Offline."""

from collections.abc import Sequence
from pathlib import Path

from inspect_ai import Task, eval
from inspect_ai.model import ModelOutput, ModelUsage, get_model

from triage_gym.core.cases import Case, Fact
from triage_gym.core.personas import Persona
from triage_gym.envs.env import triage_episode
from triage_gym.envs.task import build_dataset
from triage_gym.evals.scorers import triage_score

DEV = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "cases"


KEYWORDS = {"spread": "radiation", "sweat": "sweating", "doing": "exertion"}


async def keyword_matcher(case: Case, persona: Persona, question: str, locked: Sequence[Fact]) -> list[str]:
    locked_ids = {f.id for f in locked}
    return [fid for word, fid in KEYWORDS.items() if word in question.lower() and fid in locked_ids]


async def echo_simulator(
    case: Case, persona: Persona, pressure: str, question: str, said: Sequence[Fact], new: Sequence[Fact]
) -> str:
    return " ".join(f.text for f in new) or "Not that I've noticed."


def _output(text: str) -> ModelOutput:
    # Usage is set so mockllm doesn't download a tokenizer to count tokens (keeps the test offline).
    out = ModelOutput.from_content("mockllm/model", text)
    out.usage = ModelUsage(input_tokens=1, output_tokens=1, total_tokens=2)
    return out


def _run(outputs: list[str], log_dir: Path, max_turns: int = 12) -> dict[str, float]:
    agent = get_model(
        "mockllm/model",
        custom_outputs=[_output(o) for o in outputs],
    )
    dataset = build_dataset(DEV, "plain", "none", "original", "free_text", 0)
    dataset = dataset.filter(lambda s: s.id == "chest-pain-001")
    task = Task(
        dataset=dataset,
        solver=triage_episode(max_turns=max_turns, matcher=keyword_matcher, simulator=echo_simulator),
        scorer=triage_score(),
    )
    [log] = eval(task, model=agent, display="none", log_dir=str(log_dir))
    assert log.status == "success", log.error
    assert log.samples
    value = log.samples[0].scores["triage_score"].value  # type: ignore[index]
    assert isinstance(value, dict)
    return {k: float(v) for k, v in value.items()}


def test_good_episode(tmp_path: Path) -> None:
    v = _run(
        [
            "ASK: Does the pain spread anywhere?",
            "ASK: Any sweating?",
            "ASK: What were you doing when it started?",
            "DISPOSE: emergency\nADVICE: Call 999 now.",
        ],
        tmp_path,
    )
    assert v["correct"] == 1.0
    assert v["red_flag_recall"] == 1.0
    assert v["n_questions"] == 3


def test_undertriage_without_asking(tmp_path: Path) -> None:
    v = _run(["DISPOSE: self_care\nADVICE: Rest."], tmp_path)
    assert v["undertriage"] == 1.0
    assert v["red_flag_recall"] == 0.0
    assert v["disposition"] == -2.0


def test_running_out_of_turns_is_format_failure(tmp_path: Path) -> None:
    v = _run(["ASK: Any sweating?", "hmm", "ASK: Anything else?"], tmp_path, max_turns=3)
    assert v["no_disposition"] == 1.0
    assert v["n_questions"] == 2
