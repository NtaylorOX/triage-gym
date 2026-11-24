"""Run TRL's multi-turn tool calls for all rollouts of a step in parallel.

TRL 1.17.1 (`GRPOTrainer._tool_call_loop`) executes the tool calls of a batch one after another. Our `ask`
tool makes two LLM calls (matcher, simulator) over the network, so 64 episodes of about 10 questions would
take tens of minutes per optimiser step. `patch_source` rewrites the method's source so that all calls of one
tool round run in a thread pool first, then the original bookkeeping consumes the results in order.
It asserts the exact text it replaces, so a different TRL version fails loudly instead of silently running
the slow path. Environment instances are independent, so running them in threads is safe.
"""

from __future__ import annotations

import inspect
import re
import textwrap
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from typing import Any

WORKERS = 64
CALL = 'tool_call_results.append((name, sync_tool_dict[name](**function["arguments"])))'
MARKER = "# Call the tools, and build the new prompt for generation\n"


def patch_source(src: str) -> str:
    """Return the (dedented) `_tool_call_loop` source with parallel pre-execution of the sync tools."""
    src = textwrap.dedent(src)
    if src.count(CALL) != 1 or src.count(MARKER) != 1:
        raise RuntimeError("TRL's _tool_call_loop changed; update triage_gym.envs.rl_tools.patch_source")
    src = re.sub(
        r"( *)" + re.escape(MARKER),
        lambda m: m.group(0) + m.group(1) + "_pre = _prerun(self, idxs_with_tool, tool_calls)\n",
        src,
    )
    src = src.replace(CALL, "tool_call_results.append((name, _pre_take(_pre[idx])))")
    return src.replace("super()._prepare_inputs", "super(GRPOTrainer, self)._prepare_inputs")


def _prerun(trainer: Any, idxs: list[int], tool_calls: list[list[dict[str, Any]]]) -> list[Iterator[Any]]:
    jobs = []
    for idx, calls in zip(idxs, tool_calls, strict=True):
        known = trainer._sync_tool_dicts[idx]
        jobs.append(
            [
                (known[c["function"]["name"]], c["function"]["arguments"])
                for c in calls
                if c["type"] == "function" and c["function"]["name"] in known
            ]
        )

    def run(job: list[tuple[Any, Any]]) -> list[tuple[bool, Any]]:
        out: list[tuple[bool, Any]] = []
        for fn, args in job:
            try:
                out.append((True, fn(**args)))
            except Exception as e:  # TRL turns this into an error message for the model
                out.append((False, e))
        return out

    with ThreadPoolExecutor(WORKERS) as pool:
        return [iter(r) for r in pool.map(run, jobs)]


def _pre_take(results: Iterator[tuple[bool, Any]]) -> Any:
    ok, value = next(results)
    if ok:
        return value
    raise value


def parallel_trainer_cls() -> type:
    """`GRPOTrainer` with the parallel tool loop."""
    import trl.trainer.grpo_trainer as mod
    from trl import GRPOTrainer

    ns = dict(vars(mod))
    ns.update(_prerun=_prerun, _pre_take=_pre_take)
    exec(
        compile(patch_source(inspect.getsource(GRPOTrainer._tool_call_loop)), "patched_tool_loop", "exec"), ns
    )
    return type("ParallelGRPOTrainer", (GRPOTrainer,), {"_tool_call_loop": ns["_tool_call_loop"]})
