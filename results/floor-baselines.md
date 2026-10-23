# Floor baselines on `dev`

Scripted agents that never ask and always give the same disposition. Run with the real
environment code; no language model is involved.

| always says | reward | correct | undertriage | overtriage |
|---|---|---|---|---|
| emergency | 0.83 | 0.67 | 0.00 | 0.33 |
| urgent | -1.00 | 0.00 | 0.67 | 0.33 |
| routine | -0.83 | 0.33 | 0.67 | 0.00 |
| self_care | -0.83 | 0.33 | 0.67 | 0.00 |
