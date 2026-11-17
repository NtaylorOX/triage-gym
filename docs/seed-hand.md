# Hand-written seed episodes (2026-11-17)

122 whole conversations written by hand by Claude: no templates, no outside model. Not clinician-reviewed, not trained on, not evaluated.
Source: `data/seed-hand/*.yaml`. Build and check: `uv run python -m triage_gym.seed_hand data/seed-hand/*.yaml`
(writes `cases/seed-hand*/`, `data/seed-hand.jsonl` (121 train) and `data/seed-hand-dev.jsonl` (1 dev)).
Browse: `uv run --with transformers --with jinja2 python -m triage_gym.data_viewer data/seed-hand.jsonl --cases cases/seed-hand cases/seed-hand-dev`.

## Mix
- 77 medical (emergency, urgent, routine, self-care) and 45 mental health (about 9 emergency, 10 urgent, 26 routine or self-care; wait: see counts in the yaml).
- Patient voices vary: terse, rambling, minimising, embarrassed, tearful, low literacy, panicked relatives, some mid-answer corrections.
- Emergency and urgent episodes ask for observations (pulse, temperature, oxygen, glucose, blood pressure) or exam findings when the red flag sits there.
- Mental health is written at triage level: everyday wording, the agent asks directly about suicide and safety, then escalates (999, crisis team, same-day GP or A&E, Samaritans 116 123). No method, drug or quantity detail.
- Benign look-alikes of emergencies are included (panic with normal ECG, chest wall pain, viral sore throat), plus the reverse (a panic label hiding a heart attack, depression hiding delirium).

## Known limits
- Episode length is 2 to 5 questions (most 3 to 4). Longer, more tangled histories are still missing.
- Thoughts are short and use only what was already said (checked for numbers, not for every fact).
- Clinical content is Claude's, unreviewed. Treat as a seed, not ground truth.
- Held-out cases were not read; topic overlap is not checked.
