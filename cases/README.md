# Cases

- `dev/`: 20 hand-written synthetic cases (6 emergency, 5 urgent, 5 routine, 4 self care) for developing the harness. **Not clinically reviewed**
  (`reviewed_by: null`); gold labels are the author's best guess and are only there to exercise the code.
- `train/`: generated synthetic cases (step 4, not yet created).
- `heldout/`: sealed held-out set (Mount Sinai vignettes, licence unverified, not yet added). Never use it
  for training, prompt tuning or case design.

Format: see `docs/environment-design.md` section 1 and `src/triage_gym/cases.py`.
