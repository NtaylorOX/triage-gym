"""The episode loop as an Inspect solver. See docs/environment-design.md, section 3.

Each sample's metadata carries the case and the robustness axes: `persona`, `pressure`, `wording`,
`format` and `seed`. On return, `state.metadata["episode"]` holds the ledger and the outcome, which the
scorers read.
"""

from __future__ import annotations

from typing import Any

from inspect_ai.model import ChatMessageAssistant, ChatMessageSystem, ChatMessageUser
from inspect_ai.solver import Generate, Solver, TaskState, solver

from triage_gym.core.actions import FORMAT_REMINDER, Ask, Dispose, Invalid, parse_action
from triage_gym.core.cases import Case
from triage_gym.core.matcher import LLMMatcher, Matcher
from triage_gym.core.personas import get_persona, get_pressure
from triage_gym.core.perturb import first_message
from triage_gym.core.prompts import get_prompt
from triage_gym.core.simulator import LLMSimulator, Simulator, strip_think

LAST_TURN_NOTE = "\n\n(You have one reply left: you must DISPOSE now.)"


@solver
def triage_episode(
    max_turns: int = 12,
    matcher: Matcher | None = None,
    simulator: Simulator | None = None,
    prompt: str = "zero_shot",
) -> Solver:
    """Run one episode: the agent asks questions until it disposes or runs out of turns.

    `max_turns` counts agent replies, including the final DISPOSE. Running out without a valid
    DISPOSE is a format failure.
    """
    match = matcher or LLMMatcher()
    simulate = simulator or LLMSimulator()

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        meta = state.metadata
        case = Case.model_validate(meta["case"])
        persona = get_persona(meta["persona"])
        pressure = get_pressure(meta["pressure"])

        revealed = [f.id for f in case.volunteered]
        turns: list[dict[str, Any]] = []
        n_questions = 0
        n_invalid = 0
        result: Dispose | None = None

        state.messages = [
            ChatMessageSystem(content=get_prompt(prompt).format(max_questions=max_turns - 1)),
            ChatMessageUser(content=first_message(case, meta["wording"], meta["format"], meta["seed"])),
        ]

        for t in range(max_turns):
            state = await generate(state)
            reply = strip_think(state.output.completion)
            state.messages[-1] = ChatMessageAssistant(content=reply)
            action = parse_action(reply)
            last_turn_next = t == max_turns - 2

            if isinstance(action, Dispose):
                result = action
                turns.append({"turn": t, "action": "dispose", "agent": reply})
                break

            if isinstance(action, Invalid):
                n_invalid += 1
                answer, unlocked = FORMAT_REMINDER, []
            else:
                assert isinstance(action, Ask)
                n_questions += 1
                locked = [f for f in case.hidden if f.id not in revealed]
                unlocked = await match(case, persona, action.question, locked)
                said = [case.fact(i) for i in revealed]
                answer = await simulate(
                    case, persona, pressure, action.question, said, [case.fact(i) for i in unlocked]
                )
                revealed.extend(unlocked)

            turns.append(
                {
                    "turn": t,
                    "action": type(action).__name__.lower(),
                    "agent": reply,
                    "patient": answer,
                    "unlocked": unlocked,
                }
            )
            state.messages.append(
                ChatMessageUser(content=answer + (LAST_TURN_NOTE if last_turn_next else ""))
            )

        state.metadata["episode"] = {
            "disposition": result.level.value if result else None,
            "advice": result.advice if result else "",
            "revealed": revealed,
            "n_questions": n_questions,
            "n_invalid": n_invalid,
            "end_reason": "disposed" if result else "ran_out_of_turns",
            "turns": turns,
        }
        return state

    return solve
