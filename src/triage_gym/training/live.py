"""Live training-curve tracking: which `report_to` backends a run should use.

TensorBoard is always on (curves are also pushed to the Hub). MLflow is added when
`MLFLOW_TRACKING_URI` is set. Trackio (free, live, hosted on a private HF Space) is
added when `TRACKIO_SPACE_ID` is set, so Modal jobs and a browser can both see curves.
"""

from __future__ import annotations

import os
from collections.abc import Mapping


def report_to(env: Mapping[str, str] | None = None) -> list[str]:
    e = os.environ if env is None else env
    out = ["tensorboard"]
    if e.get("MLFLOW_TRACKING_URI"):
        out.append("mlflow")
    if e.get("TRACKIO_SPACE_ID"):
        out.append("trackio")
    return out
