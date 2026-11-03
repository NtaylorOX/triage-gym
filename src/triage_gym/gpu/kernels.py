"""Startup check of the fast kernels, so a run never silently trains on a slow fallback path.

    from triage_gym.gpu.kernels import check_kernels
    report = check_kernels("sdpa", liger=True)  # raises if a required one is missing

Qwen3.5 mixes full attention with gated delta-net (linear attention) layers. Without `flash-linear-attention`
and `causal_conv1d`, transformers runs those layers on a reference PyTorch path: correct, but much slower and
far hungrier for memory (as in the first GRPO run, see docs/sanity-gsm8k.md). Which kernels were active is
printed as one JSON line (`KERNELS {...}`) and returned, so it can be copied into the experiment log.
"""

from __future__ import annotations

import importlib.util
import json
import os
from typing import Any

REQUIRED = ("flash_linear_attention",)  # pure Triton, no compile; the gated delta-net layers need it
RECOMMENDED = ("causal_conv1d",)  # needs a compiled wheel; only the small causal conv falls back without it
OPTIONAL_ENV = "TRIAGE_KERNELS_OPTIONAL"  # comma list of kernel names to downgrade from error to warning


class KernelError(RuntimeError):
    pass


def _has(module: str) -> bool:
    return importlib.util.find_spec(module) is not None


def probe(attn_implementation: str, liger: bool) -> dict[str, Any]:
    """What is installed and requested. Does not import torch unless it is present."""
    info: dict[str, Any] = {
        "attn_implementation": attn_implementation,
        "flash_linear_attention": _has("fla"),
        "causal_conv1d": _has("causal_conv1d"),
        "flash_attn": _has("flash_attn"),
        "liger_kernel": _has("liger_kernel"),
        "liger_requested": liger,
    }
    if _has("torch"):
        import torch

        info["torch"] = torch.__version__
        info["cuda"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
            info["capability"] = list(torch.cuda.get_device_capability(0))
            info["sdpa_flash"] = bool(torch.backends.cuda.flash_sdp_enabled())
    return info


def problems(info: dict[str, Any]) -> list[str]:
    """Names of required kernels that are missing, given a `probe` result."""
    missing = [name for name in REQUIRED if not info[name]]
    if info["attn_implementation"] == "flash_attention_2" and not info["flash_attn"]:
        missing.append("flash_attn")
    if info["attn_implementation"] == "sdpa" and info.get("cuda") and not info.get("sdpa_flash"):
        missing.append("sdpa_flash")
    if info["liger_requested"] and not info["liger_kernel"]:
        missing.append("liger_kernel")
    return missing


def check_kernels(attn_implementation: str = "sdpa", liger: bool = False) -> dict[str, Any]:
    info = probe(attn_implementation, liger)
    optional = {n for n in os.environ.get(OPTIONAL_ENV, "").split(",") if n}
    missing = problems(info)
    info["missing"] = missing
    info["slow_fallbacks"] = [n for n in RECOMMENDED if not info[n]]
    info["tolerated"] = [m for m in missing if m in optional]
    print("KERNELS " + json.dumps(info), flush=True)
    fatal = [m for m in missing if m not in optional]
    if fatal:
        raise KernelError(f"slow fallback would be used, missing: {fatal}; set {OPTIONAL_ENV} to accept it")
    return info
