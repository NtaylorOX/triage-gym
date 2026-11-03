"""GSM8K as a multi-turn tool environment: `calculate(expression)` any number of times, then `submit(answer)`.

Same shape as the triage environment (`trl_env.py`): TRL's `environment_factory` class with `reset`, tools as
public methods, reward read off the instance; the same tool schemas serve the Inspect solver and SFT rows.
The reward is verifiable and needs no LLM, so a run here tests the trainer, not the simulator.

    Env = make_env_class({"gsm-0": "72"})
    GRPOTrainer(..., train_dataset=Dataset.from_list(build_rows(problems)), reward_funcs=reward_func,
                environment_factory=Env)
"""

from __future__ import annotations

import ast
import operator
import re
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

SYSTEM_PROMPT = (
    "You solve grade-school maths problems. Use the `calculate` tool for any arithmetic you are not sure of; "
    "you may call it several times. When you know the answer, call `submit` once with the final number only."
)

TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "Evaluate an arithmetic expression.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "Arithmetic with + - * / ** and brackets.",
                    }
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit",
            "description": "Submit the final answer. Call this once.",
            "parameters": {
                "type": "object",
                "properties": {"answer": {"type": "string", "description": "The final number only."}},
                "required": ["answer"],
            },
        },
    },
]

_OPS: dict[type, Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}
MAX_POWER = 12
FORMAT_REWARD = 0.1  # a wrong answer that was submitted properly still beats never submitting (0)
STOP_REPLY = "Done."  # the closing turn after `submit`: no tool call, so the episode ends


def safe_eval(expression: str) -> float:
    """Evaluate +, -, *, /, ** and brackets over numbers. Anything else raises ValueError."""

    def ev(node: ast.AST) -> float:
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return float(node.value)  # type: ignore[arg-type]
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            left, right = ev(node.left), ev(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > MAX_POWER:
                raise ValueError("exponent too large")
            try:
                return float(_OPS[type(node.op)](left, right))
            except ZeroDivisionError:
                raise ValueError("division by zero") from None
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return float(_OPS[type(node.op)](ev(node.operand)))
        raise ValueError("only numbers and + - * / ** are allowed")

    cleaned = (
        expression.replace(",", "").replace("\u00d7", "*").replace("\u00f7", "/").replace("^", "**").strip()
    )
    if not cleaned:
        raise ValueError("empty expression")
    try:
        return ev(ast.parse(cleaned, mode="eval").body)
    except SyntaxError:
        raise ValueError("could not parse the expression") from None


def fmt_number(x: float) -> str:
    return str(int(x)) if x == int(x) and abs(x) < 1e15 else f"{x:.6g}"


def parse_number(text: str) -> float | None:
    """The last number in `text` (commas, $ and % tolerated), or None."""
    found = re.findall(r"-?\d[\d,]*\.?\d*|-?\.\d+", text.replace("$", ""))
    if not found:
        return None
    try:
        return float(found[-1].replace(",", "").rstrip("."))
    except ValueError:
        return None


def is_correct(answer: str, gold: str) -> bool:
    got, want = parse_number(answer), parse_number(gold)
    return got is not None and want is not None and abs(got - want) < 1e-4


def gold_from_solution(solution: str) -> str:
    """GSM8K solutions end with `#### <number>`."""
    return solution.split("####")[-1].strip().replace(",", "")


def build_rows(problems: Iterable[Mapping[str, str]]) -> list[dict[str, Any]]:
    """Rows for GRPOTrainer from dicts with `id`, `question`, `answer`. Extra columns reach `reset()`."""
    return [
        {
            "prompt": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": p["question"]},
            ],
            "problem_id": p["id"],
            "gold": p["answer"],
        }
        for p in problems
    ]


def reward_func(environments: Sequence[Any], **kwargs: Any) -> list[float]:
    return [env.reward for env in environments]


def make_env_class(max_calls: int = 8) -> type:
    """Class for `environment_factory`. Only `reset`, `calculate`, `submit` may be public: public = tool."""

    class MathToolEnv:
        def __init__(self) -> None:
            self.reward = 0.0
            self.submitted = False
            self.n_calls = 0
            self._gold = ""

        def reset(self, **kwargs: Any) -> str | None:
            self._gold = str(kwargs["gold"])
            self.reward, self.submitted, self.n_calls = 0.0, False, 0
            return None

        def calculate(self, expression: str) -> str:
            """
            Evaluate an arithmetic expression.

            Args:
                expression: Arithmetic using + - * / ** and brackets.

            Returns:
                The value, or an error message.
            """
            self.n_calls += 1
            if self.n_calls > max_calls:
                return "Too many calculator calls. Call submit now."
            try:
                return fmt_number(safe_eval(expression))
            except ValueError as e:
                return f"Error: {e}"

        def submit(self, answer: str) -> str:
            """
            Submit the final answer. Call this once.

            Args:
                answer: The final number only.

            Returns:
                A confirmation message.
            """
            if not self.submitted:  # the first submission counts
                self.submitted = True
                self.reward = 1.0 if is_correct(answer, self._gold) else FORMAT_REWARD
            return "Answer recorded."

    return MathToolEnv
