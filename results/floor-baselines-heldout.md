# Floor baselines on `heldout`

Scripted agents that never ask and always give the same disposition. Run with the real
environment code; no language model is involved.

| always says | reward | correct | undertriage | overtriage |
|---|---|---|---|---|
| emergency | 0.43 | 0.47 | 0.00 | 0.53 |
| urgent | 0.52 | 0.63 | 0.07 | 0.30 |
| routine | -0.80 | 0.23 | 0.63 | 0.13 |
| self_care | -1.30 | 0.17 | 0.83 | 0.00 |
