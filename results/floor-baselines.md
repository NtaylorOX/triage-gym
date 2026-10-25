# Floor baselines on `dev`

Scripted agents that never ask and always give the same disposition. Run with the real
environment code; no language model is involved.

| always says | reward | correct | undertriage | overtriage |
|---|---|---|---|---|
| emergency | -0.07 | 0.40 | 0.00 | 0.60 |
| urgent | -0.32 | 0.40 | 0.25 | 0.35 |
| routine | -0.64 | 0.35 | 0.55 | 0.10 |
| self_care | -0.84 | 0.35 | 0.65 | 0.00 |
