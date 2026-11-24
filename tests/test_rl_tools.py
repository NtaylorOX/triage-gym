import re
from pathlib import Path
from typing import ClassVar

import pytest

from triage_gym.envs import rl_tools

ORIGINAL = """
    def _tool_call_loop(self, tool_calls):
        for step in range(1):
            # Call the tools, and build the new prompt for generation
            for idx in range(len(tool_calls)):
                for tool_call in tool_calls[idx]:
                    function = tool_call["function"]
                    name = function["name"]
                    sync_tool_dict = self._sync_tool_dicts[idx]
                    try:
                        if name in sync_tool_dict:
                            tool_call_results.append((name, sync_tool_dict[name](**function["arguments"])))
                    except Exception:
                        r = "error"
        return super()._prepare_inputs(r)
"""


def test_patch_source_inserts_prerun_and_replaces_call() -> None:
    out = rl_tools.patch_source(ORIGINAL)
    assert out.count("_pre = _prerun(self, idxs_with_tool, tool_calls)") == 1
    assert "_pre_take(_pre[idx])" in out
    assert "sync_tool_dict[name](**function" not in out
    assert "super(GRPOTrainer, self)._prepare_inputs" in out
    compile(out, "x", "exec")


def test_patch_source_fails_loudly_on_drift() -> None:
    with pytest.raises(RuntimeError):
        rl_tools.patch_source("def _tool_call_loop(self):\n    pass\n")


def test_prerun_runs_in_parallel_and_keeps_errors() -> None:
    class T:
        _sync_tool_dicts: ClassVar = [{"ask": lambda q: q.upper()}, {"ask": lambda q: 1 / 0}]

    calls = [
        [{"type": "function", "function": {"name": "ask", "arguments": {"q": "hi"}}}],
        [{"type": "function", "function": {"name": "ask", "arguments": {"q": "x"}}}],
    ]
    its = rl_tools._prerun(T(), [0, 1], calls)
    assert rl_tools._pre_take(its[0]) == "HI"
    with pytest.raises(ZeroDivisionError):
        rl_tools._pre_take(its[1])


def test_patches_the_installed_trl_if_present() -> None:
    trl = pytest.importorskip("trl")
    path = Path(trl.__file__).parent / "trainer" / "grpo_trainer.py"
    text = path.read_text()
    m = re.search(r"    def _tool_call_loop\(.*?\n(?=    def )", text, re.S)
    assert m
    compile(rl_tools.patch_source(m.group(0)), "x", "exec")
