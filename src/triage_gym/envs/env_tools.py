"""Tool-calling variant of the episode solver: the agent has `ask` and `dispose` tools.

Same rules and the same `state.metadata["episode"]` record as the text protocol in `env.py`, so the
scorers and summaries work unchanged. This matches how TRL's `environment_factory` trains the agent
(see docs/trl-spike.md), so a model trained with tools can be evaluated the same way.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

from inspect_ai.model import ChatMessageSystem, ChatMessageUser, execute_tools
from inspect_ai.solver import Generate, Solver, TaskState, solver
from inspect_ai.tool import Tool, ToolError, tool

from triage_gym.core.cases import Case, Disposition
from triage_gym.core.matcher import LLMMatcher, Matcher
from triage_gym.core.personas import get_persona, get_pressure
from triage_gym.core.perturb import first_message
from triage_gym.core.prompts import tool_prompt
from triage_gym.core.simulator import LLMSimulator, Simulator, strip_think
from triage_gym.envs.env import LAST_TURN_NOTE

TOOL_FORMAT_REMINDER = (
    "Please use the `ask` tool to ask a question, or the `dispose` tool to give your decision."
)


class _Episode:
    """Mutable state shared by the two tools of one sample."""

    def __init__(self, case: Case) -> None:
        self.revealed = [f.id for f in case.volunteered]
        self.n_questions = 0
        self.level: Disposition | None = None
        self.n_invalid = 0  # replies with no tool call, or a dispose call the tool rejected
        self.advice = ""
        self.turns: list[dict[str, Any]] = []


@tool(name="ask")
def ask_tool(handle: Callable[[str], Awaitable[str]]) -> Tool:
    async def execute(question: str) -> str:
        """
        Ask the patient one question.

        Args:
            question: The question to put to the patient.

        Returns:
            The patient's reply.
        """
        return await handle(question)

    return execute


@tool(name="dispose")
def dispose_tool(handle: Callable[[str, str], str]) -> Tool:
    async def execute(level: str, advice: str) -> str:
        """
        Give the final triage decision. Call this once, when you are ready to decide.

        Args:
            level: One of emergency, urgent, routine, self_care.
            advice: What to do now, and which warning signs mean seeking help sooner.

        Returns:
            A confirmation message.
        """
        return handle(level, advice)

    return execute


@solver
def triage_episode_tools(
    max_turns: int = 12,
    matcher: Matcher | None = None,
    simulator: Simulator | None = None,
    prompt: str = "zero_shot",
    force_tool: bool = False,
) -> Solver:
    """Run one episode with `ask` / `dispose` tools. `max_turns` counts agent replies, as in `env.py`.

    `force_tool` sets tool_choice to "any", so the server must return a tool call every turn. Without it the
    30B teacher answered 9 of 60 held-out vignettes with plain-text questions, never called a tool, and
    ran out of turns (docs/experiment-log.md, entry 9).
    """
    match = matcher or LLMMatcher()
    simulate = simulator or LLMSimulator()

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        meta = state.metadata
        case = Case.model_validate(meta["case"])
        persona = get_persona(meta["persona"])
        pressure = get_pressure(meta["pressure"])
        ep = _Episode(case)

        async def handle_ask(question: str) -> str:
            ep.n_questions += 1
            locked = [f for f in case.hidden if f.id not in ep.revealed]
            unlocked = await match(case, persona, question, locked)
            said = [case.fact(i) for i in ep.revealed]
            reply = await simulate(case, persona, pressure, question, said, [case.fact(i) for i in unlocked])
            ep.revealed.extend(unlocked)
            ep.turns.append({"action": "ask", "agent": question, "patient": reply, "unlocked": unlocked})
            return reply

        def handle_dispose(level: str, advice: str) -> str:
            try:
                ep.level = Disposition(level.strip().lower().replace(" ", "_").replace("-", "_"))
            except ValueError:
                raise ToolError(
                    f"Unknown level {level!r}; use emergency, urgent, routine or self_care."
                ) from None
            ep.advice = advice
            ep.turns.append({"action": "dispose", "agent": level})
            return "Decision recorded."

        state.tools = [ask_tool(handle_ask), dispose_tool(handle_dispose)]
        if force_tool:
            state.tool_choice = "any"
        state.messages = [
            ChatMessageSystem(content=tool_prompt(max_turns - 1, prompt)),
            ChatMessageUser(content=first_message(case, meta["wording"], meta["format"], meta["seed"])),
        ]

        for t in range(max_turns):
            state = await generate(state, tool_calls="none")
            message = state.output.message
            message.content = strip_think(message.text) if message.text else message.content
            if not message.tool_calls:
                ep.n_invalid += 1
                ep.turns.append({"action": "invalid", "agent": message.text})
                state.messages.append(ChatMessageUser(content=TOOL_FORMAT_REMINDER))
                continue
            result = await execute_tools(state.messages, state.tools)
            state.messages.extend(result.messages)
            if ep.level is not None:
                break
            if any(c.function == "dispose" for c in message.tool_calls):
                ep.n_invalid += 1  # dispose was called but the tool rejected the level
            if t == max_turns - 2:
                state.messages.append(ChatMessageUser(content=LAST_TURN_NOTE.strip()))

        state.metadata["episode"] = {
            "disposition": ep.level.value if ep.level else None,
            "advice": ep.advice,
            "revealed": ep.revealed,
            "n_questions": ep.n_questions,
            "n_invalid": ep.n_invalid,
            "end_reason": "disposed" if ep.level else "ran_out_of_turns",
            "turns": ep.turns,
        }
        return state

    return solve
