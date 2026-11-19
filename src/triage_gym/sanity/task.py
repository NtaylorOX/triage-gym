"""Inspect task for the GSM8K tool environment: the same eval path as `env_tools.py`.

    uv run inspect eval src/triage_gym/sanity/task.py --model openai-api/modal/<model> -T n=500 \\
        --log-dir $PWD/logs/sanity-base --max-connections 64
"""

from __future__ import annotations

from collections.abc import Callable

from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.model import ChatMessageSystem, ChatMessageUser, execute_tools
from inspect_ai.scorer import Score, Scorer, Target, accuracy, scorer, stderr
from inspect_ai.solver import Generate, Solver, TaskState, solver
from inspect_ai.tool import Tool, tool

from triage_gym.sanity.data import load_problems
from triage_gym.sanity.math_env import SYSTEM_PROMPT, fmt_number, is_correct, safe_eval

REMINDER = "Please use the `calculate` tool, or the `submit` tool to give your final answer."


@tool(name="calculate")
def calculate_tool() -> Tool:
    async def execute(expression: str) -> str:
        """
        Evaluate an arithmetic expression.

        Args:
            expression: Arithmetic using + - * / ** and brackets.

        Returns:
            The value, or an error message.
        """
        try:
            return fmt_number(safe_eval(expression))
        except ValueError as e:
            return f"Error: {e}"

    return execute


@tool(name="submit")
def submit_tool(record: Callable[[str], None]) -> Tool:
    async def execute(answer: str) -> str:
        """
        Submit the final answer. Call this once.

        Args:
            answer: The final number only.

        Returns:
            A confirmation message.
        """
        record(answer)
        return "Answer recorded."

    return execute


@solver
def math_episode(max_turns: int = 10, force_tool: bool = False) -> Solver:
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        answers: list[str] = []
        n_invalid = 0
        state.tools = [calculate_tool(), submit_tool(answers.append)]
        if force_tool:
            state.tool_choice = "any"
        state.messages = [
            ChatMessageSystem(content=SYSTEM_PROMPT),
            ChatMessageUser(content=state.metadata["question"]),
        ]
        for _ in range(max_turns):
            state = await generate(state, tool_calls="none")
            if not state.output.message.tool_calls:
                n_invalid += 1
                state.messages.append(ChatMessageUser(content=REMINDER))
                continue
            result = await execute_tools(state.messages, state.tools)
            state.messages.extend(result.messages)
            if answers:
                break
        stopped = None
        if answers:  # as TRL's loop does: generate once more and see whether the model stops by itself
            state.tool_choice = "auto"
            state = await generate(state, tool_calls="none")
            stopped = not state.output.message.tool_calls
        state.metadata["episode"] = {
            "answer": answers[0] if answers else None,
            "n_invalid": n_invalid,
            "stopped_after_submit": stopped,
        }
        return state

    return solve


@scorer(metrics=[accuracy(), stderr()])
def gsm8k_score() -> Scorer:
    async def score(state: TaskState, target: Target) -> Score:
        answer = state.metadata["episode"]["answer"]
        ok = answer is not None and is_correct(answer, target.text)
        return Score(
            value=1.0 if ok else 0.0, answer=answer, explanation="submitted" if answer else "no submission"
        )

    return score


@task
def gsm8k_tools(
    split: str = "test",
    n: int = 500,
    seed: int = 0,
    offset: int = 0,
    max_turns: int = 10,
    force_tool: bool = False,
) -> Task:
    problems = load_problems(split, n, seed, offset)
    samples = [
        Sample(id=p["id"], input=p["question"], target=p["answer"], metadata={"question": p["question"]})
        for p in problems
    ]
    return Task(
        dataset=MemoryDataset(samples, name=f"gsm8k-{split}"),
        solver=math_episode(max_turns, force_tool),
        scorer=gsm8k_score(),
    )
