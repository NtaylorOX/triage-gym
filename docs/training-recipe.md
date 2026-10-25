# Training recipe: what we follow, and why

General practice for agentic, multi-turn SFT and RL, written from memory of the literature and common practice. Not checked against
papers in this repo, so treat specifics (ratios, hyperparameters) as starting points we test, not facts.

1. **Data quality before model size.** A few hundred checked episodes beat thousands of noisy ones. Every training episode passes a gate
   (`episode_gate.py`): a decision was made, the label is acceptable, every red flag was asked about, questions are within budget.
   Case labels are also data: our synthetic train cases are unreviewed and some gold labels look doubtful (see log entry 10), so audit them first.
2. **SFT to teach the format and a sensible habit, not to reach the ceiling.** LoRA, loss on assistant turns only, small learning rate, 2 to 3
   epochs, held-out validation split by case. Stop on validation loss and on the held-out task metric, whichever turns first.
3. **Rejection sampling for more data.** Sample several episodes per case from the best available teacher, keep only those that pass the gate,
   and keep the best one or two per case. Mix patient personas so the agent does not learn one patient style.
4. **Preference tuning (DPO or similar) on pairs** built from the same cases: a gated episode against one that under-triages or skips a red flag.
   This targets the failure we care about directly and needs no reward model.
5. **RL last, and only with a reward we have attacked.** GRPO-style training on `scoring.py` once SFT is stable. Before any RL, run the
   constant-answer floors and the balanced reward (done); during RL, watch for the agent skipping questions or always escalating.
   Keep a KL penalty to the SFT model and a hard cap on turns.
6. **Safety asymmetry is part of the objective.** A missed emergency is far worse than over-triage. Report under-triage and red-flag recall
   next to reward, never reward alone.
7. **Evaluate honestly.** Sealed held-out (60) plus low-acuity controls (40), several seeds, standard errors, one change at a time, and every
   number linked to a log or committed result. The simulator, matcher and teacher being one model is a known bias; vary them when we can.
8. **Record each experiment** in `docs/experiment-log.md` the same day.
