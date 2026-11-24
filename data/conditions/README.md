# Condition library (casebank v5)

Authored by Claude, not clinician-reviewed. One entry per clinical story; `python -m triage_gym.data.casebank data/conditions/*.yaml`
expands it into cases (`cases/train-v5/`, `cases/dev-v5/`) and authored episodes (`data/pilot/episodes-v5*.yaml`).

Keys: `id`, `gold`, `age: [lo, hi]`, optional `sex` and `acc`; `open` (openings), `vol` (volunteered facts), `why` (reason sentence, wrapped
into the advice by acuity); one string or a list of wordings for each slot `s1` (timeline), `s2` (chest/breathing), `s3` (bleeding/vomiting),
`s4` (neurology), `s5` (fever/rash/pain), `hist`, `tests`, `vitals`, `exam`; `rf` lists the slots that are red flags, `dis` the ones that are
alarming-sounding but benign. Numbers: `{lo-hi}` (int) or `{lo-hi:d}` (d decimals). Slots left out get a generic negative answer.
Held-out cases were not read when writing this library.
