"""The SFT-then-GRPO training run as plain scripts: one config file, one run folder, any machine.

`scripts/*.py` are thin entry points into these modules. The same code runs on Kaggle (2x T4), on a
local GPU, or with the patient simulator on another machine: only the config differs.
"""
