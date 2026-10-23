"""Rotate training jobs across free GPU providers, resuming from Hugging Face Hub checkpoints.

See docs/gpu-rotation.md. Only the Kaggle launcher is implemented; the other providers are profiles
(quota and limits) so the planner can reason about them.
"""
