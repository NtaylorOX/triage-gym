# Qwen3-8B GRPO on Modal: first end-to-end run (2026-12-01)

**What was run.** `scripts/pipeline.py --config configs/run-modal-h100-qwen3-8b.yaml` on one Modal H100: Qwen3-8B policy (LoRA r=16, bf16), thinking off, no SFT, GRPO from the base model; Qwen3-1.7B as patient simulator and matcher on the same card.
100 steps x 32 episodes (4 cases x 8 generations), lr 1e-5, per-episode question budget 4 to 10 with reminders, truncated episodes punished (settings from PR #35), no dev eval during training. Then base and tuned were scored on 60 dev cases (not the sealed held-out set), one episode each.
One seed. Run id `20261201-072821`; adapters, MLflow db and transcripts are in `NTaylor/triage-gym-checkpoints/modal-runs/20261201-072821/`; the numbers below are committed in `results/modal-8b/`.

## Results
| | reward (SE) | correct | under-triage | over-triage | red-flag recall | questions |
|---|---|---|---|---|---|---|
| base Qwen3-8B | 0.252 (0.133) | 58.3% | 16.7% | 25.0% | 0.86 | 3.95 |
| after 100 GRPO steps | 0.027 (0.157) | 53.3% | 25.0% | 21.7% | 0.79 | 3.13 |

Mean **training** reward by block of 20 steps (32 episodes per step, per-step std about 1): -0.08, 0.05, 0.14, 0.21, 0.00. Mean completion length stayed 325 to 355 tokens and no episode was truncated.

**Reading.** Training reward rose over the first 80 steps, then fell back to about zero in the last 20. On the dev cases the tuned adapter is not better than the base (difference -0.22, about 1.1 combined standard errors, so not distinguishable from noise or from a small loss). This run does not show an improvement; it shows the whole loop works at 8B.
Not known: why reward fell after step 80 (learning rate, noisy small batches, the simulator's reward noise, or too few distinct cases in the training mix are all untested). The adapter at the best training block was not saved separately (saves every 5 steps are kept only for the last two).

## Cost and speed (Modal billing summary, not the ledger)
- Smoke test: image build about 2.5 min (CPU), 8B download and 2 steps, first step 35 s. Two smoke attempts together $1.28.
- Full run about $4.9 of H100 time (the December total after all three jobs reads $6.20). Roughly 1 h wall clock including start-up and the two final evals. So a 32-episode step cost about $0.03 to $0.05 and took about 30 to 40 s, far below the 1.5 to 3 min estimated beforehand.

## Problems found and how they were resolved
1. `--smoke` forces `eval_every=1`, which starts a third vLLM (the 8B policy for dev evals); the card had only 18 GB free when the trainer's vLLM started and the run failed. Fix: pass `--set eval_every=0` (single-GPU layout); base vs tuned is scored afterwards.
2. The spend guard did not allow 80 GB cards and counts worst cases, so a 4 h job after two smoke runs would have been refused. Fix: 80 GB cards with their own limits (PR #38) and a 3 h job; the ledger was not edited by hand.
3. The image uses vLLM 0.32.0 while TRL 1.16.0 documents 0.22 to 0.31. It worked here; a `CUDA Error: invalid argument` from the vLLM allocator appeared once at teardown after training finished and did no harm.
4. `modal` must be on `PATH` for `python -m triage_gym.gpu submit` (use the venv's `bin`).

## Not done / next
- No second seed, no held-out scores, labels unreviewed by a clinician.
- Cheap next experiments, now that a run costs about $5: lower lr or more cases per step, checkpoint selection on dev reward (set `eval_every` with a smaller policy memory share or evaluate saved adapters afterwards), SFT first.
- A larger model does not fit this layout on 80 GB (14B bf16 weights are 28 GB, twice in memory with the colocated vLLM).
