"""Provider profiles: what each free tier offers. Figures are from provider pages read on 2026-10-23.

`verified` says how firmly: "primary" = read on the provider's own page, "secondary" = third-party page
only, "unverified" = from memory. Keep the marking until re-checked (docs/gpu-rotation.md).
"""

from __future__ import annotations

from dataclasses import dataclass

from triage_gym.gpu.quota import Limit


@dataclass(frozen=True)
class Profile:
    name: str
    gpu: str
    vram_gb: int
    session_hours: float
    limit: Limit
    headless: bool  # a job can be launched and collected without a browser
    internet: bool
    verified: str
    note: str = ""


PROFILES: dict[str, Profile] = {
    "kaggle": Profile(
        "kaggle",
        "T4 x2 or P100",
        16,
        9.0,
        Limit(30, "week"),
        True,
        True,
        "unverified",
        "Quota and session length from memory (docs pages did not render); push/status/output confirmed "
        "from the kaggle-api docs. Internet needs a phone-verified account.",
    ),
    "modal": Profile(
        "modal",
        "T4/L4/A10/L40S/A100",
        24,
        24.0,
        Limit(30, "month", "usd"),
        True,
        True,
        "primary",
        "$30/month free credit on Starter; per-second billing (L4 $0.000222/s ~= $0.80/h).",
    ),
    "lightning": Profile(
        "lightning",
        "T4 to H100 (credits)",
        16,
        4.0,
        Limit(30, "month", "usd"),
        True,
        True,
        "primary",
        "Free plan: 30 credits, one Studio restarting every 4 h, 2 concurrent GPUs, 200 GB storage. "
        "Credit-to-hour rate and the SDK job API still to confirm.",
    ),
    "colab": Profile(
        "colab",
        "T4 (not guaranteed)",
        16,
        12.0,
        Limit(12, "day"),
        False,
        True,
        "primary",
        "Limits are dynamic and unpublished. A Colab CLI exists (June 2026, secondary source only), "
        "gated by subscription/quota; free-tier use unconfirmed.",
    ),
    "local": Profile(
        "local",
        "RTX 5080",
        16,
        24.0,
        Limit(1e9, "day"),
        True,
        True,
        "primary",
        "Owner's machine: no quota. Inference, smoke tests and small-model training.",
    ),
}
