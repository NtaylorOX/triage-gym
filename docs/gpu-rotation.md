# Free GPU rotation

Status: Modal (first choice), Kaggle (backup) and local (RTX 5080) launchers written and tested offline with fake CLIs. **Nothing here has run against a
real provider yet.** Figures were read on 2026-10-23; `verified` says how firmly.

## Provider tiers (for LoRA SFT and small RL on ~4B models)

| Provider | Free allowance | GPU | Session | Headless launch | Checkpoints persist? | Verified |
|---|---|---|---|---|---|---|
| Kaggle | about 30 GPU h/week (memory) | T4 x2 or P100, 16 GB each (memory) | about 9 h (memory) | Yes: `kaggle kernels push -p DIR [--accelerator ID] [-t SECS]` uploads **and runs**; `status`, `output` | Only `/kaggle/working` outputs of a finished run; push to the Hub during training | CLI: primary (kaggle-api docs). Quotas: **unverified**, Kaggle's docs pages did not render |
| Modal | $30/month credit, up to 10 concurrent GPUs | T4, L4, A10, L40S, A100 40/80 GB, H100 and more; `gpu=` takes a name or a fallback list | Per-attempt `timeout` 1 s to 24 h | Yes: `modal run --detach app.py`; secrets via `modal secret create` | Volumes need `commit()`; not guaranteed lossless, so also push to the Hub | Pricing, GPU, timeout, volume, secret and CLI pages: primary |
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

## Strategy: small first, scale by config
Prove the idea on small models using the local RTX 5080 (16 GB) and Modal's free credit, with Kaggle as
backup. If it looks worthwhile, scale to larger models on a paid GPU by editing the job spec: `JobSpec.gpu`
(`gpus.py` lists VRAM and $/hour for L4 to H100), `min_vram_gb`, `providers`. Nothing else changes, because
every provider runs the same command with the same `TRIAGE_RUN_ID` / `TRIAGE_HUB_REPO` and resumes from the Hub.

Rough Modal cost per $30 (per-second price x 3600): L4 about 37 h, A10 27 h, L40S 15 h, A100-40GB 14 h, H100 about 7.6 h.
L4 is fine for LoRA SFT of ~4B models; its low memory bandwidth makes vLLM rollouts slow, so RL wants L40S or A100.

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
- `modal.ModalLauncher`: stages a one-file Modal app plus the shared bootstrap (`bootstrap.py`), runs `modal run --detach`.
  Two points are **unverified**: that `spawn()` from a detached entrypoint returns while the function keeps running, and the field names of `modal app list --json`.
- `local.LocalLauncher`: runs the command on this machine, no quota.
- `rotate.plan/submit`: first provider in `JobSpec.providers` (default modal, kaggle, local) that has a launcher, fits VRAM/internet and has quota left. Modal cost is hours x the chosen GPU's $/h.

```
uv run python -m triage_gym.gpu used
uv run python -m triage_gym.gpu plan job.json
uv run python -m triage_gym.gpu submit job.json --kaggle-owner NtaylorOX
```

## Never exceed the free credit (hard rule)
Layers, details in `gpu/guard.py`:
1. **Set the Modal workspace budget** at modal.com/settings/usage (owners and managers only). Modal's budgets page describes it as a hard cap that stops workloads once out-of-pocket charges would start, defaulting to the usage limit minus credits. **Set the spend limit to $0** so nothing past the credit can be charged. This is the real protection; I have not tested it.
2. **Before launch** the helper refuses unless: GPU is in the allowlist (T4, L4, A10, L40S, A100-40GB), `expected_hours` is at most 6, the estimate is at most $12, and month-to-date plus the job stays under $25. The estimate is hours x GPU price x 1.25 margin for CPU and memory (unverified), and it is printed on submit.
3. **In the generated app:** `timeout` equals the planned hours (Modal kills the function), `max_containers=1`, no retries.
The month-to-date figure comes from the local ledger, so it misses anything launched outside this helper; layer 1 covers that. Stop a stray app with `modal app stop NAME`.

## Needs Niall (once)
0. Modal: `pip install modal`, `modal setup`, add a payment method (Modal's GPU docs say a GPU needs one on file), set the workspace spend limit to $0 as above, then
   `modal secret create triage-gym HF_TOKEN=$HF_TOKEN GH_TOKEN=$GH_TOKEN` from your shell.
1. Kaggle (backup): API token in `~/.kaggle/access_token` or `KAGGLE_API_TOKEN` on the machine that launches; phone-verify the account (internet and GPU); in notebook settings add secrets `HF_TOKEN` and `GH_TOKEN` (private repo clone).
2. A private Hub model repo for checkpoints; set it in the job's `hub_repo`.
3. First real run: `src/triage_gym/training/train.py` (LoRA SFT, resumes from and pushes to the Hub) is written but **never run**; try `configs/sft-smoke.yaml` locally on the 5080 first. It needs `data/sft.jsonl` from `triage_gym.data.sft_data`.

## Not done
Lightning and Colab launchers; polling loop that auto-resubmits on quota-exhausted failure; running anything for real.
