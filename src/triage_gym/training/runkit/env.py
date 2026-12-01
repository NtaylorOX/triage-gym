"""Process setup that must happen before torch is imported, and secrets from Kaggle or the environment."""

from __future__ import annotations

import contextlib
import os

from triage_gym.training.runkit.config import RunConfig

SECRETS = (
    "HF_TOKEN",
    "MLFLOW_TRACKING_URI",
    "MLFLOW_TRACKING_USERNAME",
    "MLFLOW_TRACKING_PASSWORD",
    "SIM_API_KEY",
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_AUTH_TOKEN",
)


def load_secrets() -> None:
    """Copy secrets from Kaggle's store into the environment (no-op elsewhere; existing variables win)."""
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore[import-not-found]
    except ImportError:
        return
    client = UserSecretsClient()
    for name in SECRETS:
        if os.environ.get(name):
            continue
        with contextlib.suppress(Exception):
            os.environ[name] = client.get_secret(name)


def setup_process(cfg: RunConfig) -> None:
    """Call first thing in a stage script, before importing torch, transformers or trl."""
    load_secrets()
    os.environ.setdefault(
        "PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True"
    )  # less fragmentation (the step-4 OOM)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(
        cfg.trainer_gpu
    )  # the trainer and its colocated vLLM use one GPU only
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
