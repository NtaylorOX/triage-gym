import pytest

from triage_gym.gpu import kernels
from triage_gym.gpu.modal import build_steps
from triage_gym.gpu.spec import JobSpec


def info(**kw: object) -> dict[str, object]:
    base: dict[str, object] = {
        "attn_implementation": "sdpa",
        "flash_linear_attention": True,
        "causal_conv1d": True,
        "flash_attn": True,
        "liger_kernel": True,
        "liger_requested": True,
    }
    return {**base, **kw}


def test_all_present_is_clean() -> None:
    assert kernels.problems(info()) == []


def test_missing_kernels_named() -> None:
    assert kernels.problems(info(flash_linear_attention=False)) == ["flash_linear_attention"]
    assert kernels.problems(info(cuda=True, sdpa_flash=False)) == ["sdpa_flash"]
    assert kernels.problems(info(attn_implementation="flash_attention_2", flash_attn=False)) == ["flash_attn"]


def test_check_raises_unless_tolerated(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(kernels, "probe", lambda a, liger: info(flash_linear_attention=False))
    with pytest.raises(kernels.KernelError):
        kernels.check_kernels()
    monkeypatch.setenv(kernels.OPTIONAL_ENV, "flash_linear_attention")
    assert kernels.check_kernels()["tolerated"] == ["flash_linear_attention"]


def test_missing_conv_is_reported_not_fatal(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(kernels, "probe", lambda a, liger: info(causal_conv1d=False))
    assert kernels.check_kernels()["slow_fallbacks"] == ["causal_conv1d"]


def test_build_steps() -> None:
    spec = JobSpec(
        run_id="abc", command="x", hub_repo="r", build_pip=["trl", "vllm"], build_kernels=["flash-attn"]
    )
    out = build_steps(spec)
    assert (
        ".pip_install(*['trl', 'vllm'])" in out
        and "--no-build-isolation flash-attn" in out
        and "FLASH_ATTN_CUDA_ARCHS=89" in out
    )
    assert build_steps(JobSpec(run_id="abc", command="x", hub_repo="r")) == ""
