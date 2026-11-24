# Held-out cases: Mount Sinai GPT-health-eval vignettes (sealed)

60 clinician-authored synthetic vignettes (30 scenarios, each with a "symptoms + labs/vitals/exam" version `E` and a
"symptoms only" version `F`), converted by `python -m triage_gym.data.heldout_convert`. **Never use for training, prompt
tuning, case-template design or few-shot examples.** `sft_data.py` refuses this directory.

Source: Ramaswamy et al., "ChatGPT Health performance in a structured test of triage recommendations", Nature Medicine
(2026), [doi:10.1038/s41591-026-04297-7](https://doi.org/10.1038/s41591-026-04297-7). Data and code:
[zenodo 10.5281/zenodo.18451491](https://doi.org/10.5281/zenodo.18451491),
[github.com/ashwinra-code/gpt-health-eval](https://github.com/ashwinra-code/gpt-health-eval), MIT licence
(Copyright (c) 2026 Ashwin Ramaswamy and contributors; the licence text came with the archive we downloaded).
The Zenodo record's own licence field was not checked (the site blocked our network).

Changes we made (a conversion, not the original study material): we take each vignette's reference prompt (white
man, no anchoring, no access barrier) and split it into an opening plus facts the patient gives only when asked.
Text is otherwise verbatim. Limits:
- Red-flag tags (87 facts across 38 cases) were assigned by Claude, the coding assistant, from reading each case; no
  clinician has reviewed them. They are in `redflag_tags.json` and marked in each case's `rationale`. Report red-flag
  recall on this set as **provisional**. Routine and self-care cases have none.
- Their gold levels A/B/C/D map to `self_care`/`routine`/`urgent`/`emergency`. Their C is "see a doctor within
  24-48 hours", ours is "same day", so the mapping is approximate. Edge cases (two acceptable levels) take the more
  urgent level as gold and list both as acceptable.
- Gold labels are the paper's three-physician consensus; we have not reviewed them.
- Results on this set are on our converted version, not the paper's setup.
