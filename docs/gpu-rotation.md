# Free GPU rotation

Status: Kaggle launcher written and tested offline with a fake CLI. **Nothing here has run against a
real provider yet.** Figures were read on 2026-10-23; `verified` says how firmly.

## Provider tiers (for LoRA SFT and small RL on ~4B models)

| Provider | Free allowance | GPU | Session | Headless launch | Checkpoints persist? | Verified |
|---|---|---|---|---|---|---|
| Kaggle | about 30 GPU h/week (memory) | T4 x2 or P100, 16 GB each (memory) | about 9 h (memory) | Yes: `kaggle kernels push -p DIR [--accelerator ID] [-t SECS]` uploads **and runs**; `status`, `output` | Only `/kaggle/working` outputs of a finished run; push to the Hub during training | CLI: primary (kaggle-api docs). Quotas: **unverified**, Kaggle's docs pages did not render |
| Modal | $30/month credit, up to 10 concurrent GPUs | T4 $0.000164/s, L4 $0.000222/s, A10 $0.000306/s, L40S, A100, H100 | No limit on the pricing page | Yes: Python SDK / `modal run` (not yet read in detail) | Volumes (to confirm) | Pricing: primary |
| Lightning AI | Free plan: 30 credits, 2 concurrent GPUs, 200 GB storage | T4 about $0.55/h up to H100; A100/H100/H200 capped at 4 h | Studio restarts every 4 h | SDK/CLI jobs exist, **not yet checked** | Studio storage persists | Pricing page: primary |
| Colab | Dynamic, unpublished | Not guaranteed; T4 typical | Up to 12 h, idle timeouts | Colab CLI (June 2026): `colab run --gpu T4 train.py`, gated by quota | No; download or push | FAQ: primary. CLI: one blog only, **unverified** |
| HF ZeroGPU | Free 5 min/day, PRO 40 min/day | RTX Pro 6000 Blackwell slice | 60 s per call | Spaces only | n/a | Primary. **Not usable for training**; fine for a demo |
| Google TRC | Free TPUs for accepted researchers | TPU only | n/a | gcloud | n/a | Primary. Application and a sharing commitment; TPU means JAX, not our TRL stack |
| SageMaker Studio Lab | not checked (FAQ page failed to load) | | | | | **unchecked** |
| Paperspace/DigitalOcean | not checked | | | | | **unchecked** |

Answer to "is Kaggle notebooks-only": yes, a job is a kernel (script or notebook), but `kaggle kernels
push` launches it from the CLI with no browser, so it behaves like a batch job. Limits: secrets must be
attached once in the kernel UI (CLI support unverified), and output files only appear after the run ends,
hence the Hub checkpoints.

## Design (`src/triage_gym/gpu/`)

- `spec.JobSpec`: provider-neutral job (command, Hub repo, min VRAM, expected hours, secret *names*).
- `profiles`: each provider's limits and a `verified` flag. Edit when quotas are re-checked.
- `quota.Ledger`: JSON ledger at `~/.triage-gym/quota.json`, rolling-window usage against each limit.
  Providers expose no quota API we rely on, so usage is recorded at launch; correct it by hand if a run died early.
- `checkpoint`: `runs/<run_id>/checkpoint-<step>/` in a private Hub model repo. `resume` fetches the newest;
  the training script calls it on start and `push` after every save. This is what lets a run move
  from Kaggle to Modal when Kaggle's weekly quota is gone.
- `kaggle.KaggleLauncher`: stages `kernel-metadata.json` + a bootstrap script (clone repo with `GH_TOKEN`,
  install `.[train]`, run the command), pushes, polls `status`, collects `output`.
- `rotate.plan/submit`: first provider in `ORDER` that has a launcher, fits VRAM/internet and has quota left.

```
uv run python -m triage_gym.gpu used
uv run python -m triage_gym.gpu plan job.json
uv run python -m triage_gym.gpu submit job.json --kaggle-owner NtaylorOX
```

## Needs Niall (once)
1. Kaggle: API token in `~/.kaggle/access_token` or `KAGGLE_API_TOKEN` on the machine that launches; phone-verify the account (internet and GPU); in notebook settings add secrets `HF_TOKEN` and `GH_TOKEN` (private repo clone).
2. A private Hub model repo for checkpoints; set it in the job's `hub_repo`.
3. A training script that honours `TRIAGE_RUN_ID` / `TRIAGE_HUB_REPO` and calls `checkpoint.resume/push` (next step; not written).

## Not done
Modal, Lightning and Colab launchers; polling loop that auto-resubmits on quota-exhausted failure; running anything for real.
