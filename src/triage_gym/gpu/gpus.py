"""Modal GPU menu: VRAM (GB, from NVIDIA specs, not Modal's page) and $/hour (per-second price x 3600).

Per-second prices from modal.com/pricing, read 2026-10-23.
"""

GPUS: dict[str, tuple[int, float]] = {
    "T4": (16, 0.59),
    "L4": (24, 0.80),
    "A10": (24, 1.10),
    "L40S": (48, 1.95),
    "A100-40GB": (40, 2.10),
    "A100-80GB": (80, 2.50),
    "H100": (80, 3.95),
}
