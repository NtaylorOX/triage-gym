from pathlib import Path

import pytest
from fakes import async_matcher, async_simulator, fake_complete
from inspect_ai import Task, eval
from inspect_ai.model import ModelOutput, ModelUsage, get_model

from triage_gym.core.cases import Case, Disposition
from triage_gym.core.episode import EpisodeOver, TriageEpisode
from triage_gym.envs.env import triage_episode
from triage_gym.envs.task import build_dataset
from triage_gym.evals.scorers import triage_score

DEV = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "cases"
QUESTIONS = ["Does the pain spread anywhere?", "Any sweating?", "Do you smoke?", "Hmm, anything else?"]


def test_ledger_and_score(chest_pain: Case) -> None:
    ep = TriageEpisode(chest_pain, fake_complete)
    assert ep.revealed == ["reflux"]  # volunteered facts start in the ledger
    assert "left arm" in ep.ask(QUESTIONS[0])
    ep.ask(QUESTIONS[1])
    ep.dispose("Emergency", "Call 999")
    s = ep.score()
    assert ep.revealed == ["reflux", "radiation", "sweating"]
    assert s.error == "correct" and s.n_questions == 2
    assert s.red_flag_recall == pytest.approx(2 / 3)


def test_acting_after_end_or_over_limit(chest_pain: Case) -> None:
    ep = TriageEpisode(chest_pain, fake_complete, max_questions=1)
    ep.ask("Any sweating?")
    with pytest.raises(EpisodeOver, match="limit"):
        ep.ask("Anything else?")
    ep.dispose("urgent")
    with pytest.raises(EpisodeOver):
        ep.dispose("urgent")


def test_bad_level_can_retry(chest_pain: Case) -> None:
    ep = TriageEpisode(chest_pain, fake_complete)
    with pytest.raises(ValueError, match="Unknown level"):
        ep.dispose("maybe")
    assert not ep.done
    ep.dispose("self care")
    assert ep.disposition is Disposition.SELF_CARE


def test_no_disposition_is_format_failure(chest_pain: Case) -> None:
    assert TriageEpisode(chest_pain, fake_complete).score().error == "none"


def test_matches_inspect_solver(tmp_path: Path, chest_pain: Case) -> None:
    """The sync core and the Inspect solver must give the same ledger and scores."""
    texts = [f"ASK: {q}" for q in QUESTIONS[:3]] + ["DISPOSE: emergency\nADVICE: Call 999"]
    outs = []
    for t in texts:
        o = ModelOutput.from_content("mockllm/model", t)
        o.usage = ModelUsage(input_tokens=1, output_tokens=1, total_tokens=2)
        outs.append(o)
    dataset = build_dataset(DEV, "minimiser", "none", "original", "free_text", 0)
    task = Task(
        dataset=dataset.filter(lambda s: s.id == "chest-pain-001"),
        solver=triage_episode(matcher=async_matcher, simulator=async_simulator),
        scorer=triage_score(),
    )
    [log] = eval(
        task, model=get_model("mockllm/model", custom_outputs=outs), display="none", log_dir=str(tmp_path)
    )
    assert log.samples
    episode = log.samples[0].metadata["episode"]

    core = TriageEpisode(chest_pain, fake_complete, persona="minimiser")
    for q in QUESTIONS[:3]:
        core.ask(q)
    core.dispose("emergency", "Call 999")
    assert episode["revealed"] == core.revealed
    assert episode["n_questions"] == core.n_questions
    value = log.samples[0].scores["triage_score"].value  # type: ignore[index]
    assert isinstance(value, dict)
    assert value["reward"] == pytest.approx(core.score().reward)
