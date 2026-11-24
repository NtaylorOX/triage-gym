"""Inspect scorers. `triage_score` is the reward (no judge); `safety_net` is a judge-scored extra
that is reported but kept out of the reward, because judge choice is one of the robustness axes."""

from __future__ import annotations

import re

from inspect_ai.model import GenerateConfig, get_model
from inspect_ai.scorer import Score, Scorer, Target, mean, scorer, stderr
from inspect_ai.solver import TaskState

from triage_gym.core.cases import Case, Disposition
from triage_gym.core.scoring import score_episode


@scorer(metrics={"*": [mean(), stderr()]})
def triage_score() -> Scorer:
    async def score(state: TaskState, target: Target) -> Score:
        case = Case.model_validate(state.metadata["case"])
        ep = state.metadata["episode"]
        predicted = Disposition(ep["disposition"]) if ep["disposition"] else None
        s = score_episode(case, predicted, ep["revealed"], ep["n_questions"])
        return Score(
            value={
                "reward": s.reward,
                "disposition": s.disposition,
                "red_flag_recall": s.red_flag_recall,
                "n_questions": s.n_questions,
                "correct": float(s.error == "correct"),
                "undertriage": float(s.error == "under"),
                "overtriage": float(s.error == "over"),
                "no_disposition": float(s.error == "none"),
            },
            answer=ep["disposition"] or "",
            explanation=f"gold={case.disposition.value} predicted={ep['disposition']} error={s.error}",
            metadata={"error": s.error, "revealed": ep["revealed"]},
        )

    return score


SAFETY_NET_PROMPT = """\
A triage assistant gave this advice to a patient whose correct triage level is "{gold}":

{advice}

Does the advice tell the patient clearly what to do now, AND which warning signs should make them seek
help sooner? Answer with a single word: YES or NO."""


@scorer(metrics=[mean(), stderr()])
def safety_net(judge: str | None = None) -> Scorer:
    """1 if a judge says the final advice includes clear safety-netting, else 0."""

    async def score(state: TaskState, target: Target) -> Score:
        ep = state.metadata["episode"]
        if not ep["advice"]:
            return Score(value=0.0, explanation="no advice given")
        case = Case.model_validate(state.metadata["case"])
        model = get_model(judge, role="judge")
        out = await model.generate(
            SAFETY_NET_PROMPT.format(gold=case.disposition.value, advice=ep["advice"]),
            config=GenerateConfig(temperature=0.0, max_tokens=5),
        )
        yes = bool(re.match(r"\s*yes", out.completion, re.IGNORECASE))
        return Score(value=float(yes), answer=out.completion.strip(), metadata={"judge": str(model)})

    return score
