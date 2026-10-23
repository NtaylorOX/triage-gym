# Stack (proposal)

Status: proposal for review. Nothing here is installed or run, and every claim about third-party
tools below is from memory and **(unverified)** until checked against each project's docs.

## Recommendation: Hugging Face standard stack

| Job | Choice | Why |
|---|---|---|
| Evaluation | Inspect (already in) | Logs, model roles and sweeps; works with any provider |
| Models and tokenisers | `transformers` | The common format; what the Hub and most tooling expect |
| SFT | TRL `SFTTrainer` + PEFT (LoRA/QLoRA) | Runs on a single free GPU; adapters are small to share |
| Multi-turn RL | TRL (GRPO-style trainer) with our environment as the rollout and reward | Same ecosystem as SFT, so one config style and one checkpoint format |
| Fast generation | vLLM, for RL rollouts and later for serving | Much faster sampling than `generate`, and the usual OpenAI-compatible server |
| Quantisation | bitsandbytes for training; AWQ/GPTQ or similar for serving | Fits larger bases in 16 GB |
| Publishing | Hugging Face Hub (models, datasets, a Space, blog posts) | Matches the roadmap goal |
| Tracking | Inspect logs for evals; Weights & Biases or Trackio for training (TODO(you): pick) | |

Pipeline: Inspect harness (done) -> prompted baselines -> SFT on traces from the environment ->
multi-turn RL where each rollout is one episode and the reward is `scoring.py`'s `reward`.

## Multi-turn RL support
Checked against the TRL docs on 2026-10-23 (see `docs/trl-spike.md`): GRPO has `environment_factory`
for multi-turn tool-calling environments, and `trl_env.py` adapts our episode to it. Not yet run on a
GPU, so stability and speed are **unverified**. Fallback: a custom rollout loop with vLLM sampling and
TRL for the optimiser step.

## Where NVIDIA tooling fits

| Tool | Fit on free GPUs |
|---|---|
| CUDA, PyTorch, bitsandbytes | Used implicitly everywhere; nothing to choose |
| vLLM | Runs on NVIDIA GPUs; fine on free T4/L4-class cards for small models **(unverified)** |
| NeMo-RL / NeMo framework | Aimed at multi-GPU, multi-node training; heavy to set up. Poor fit for free single-GPU sessions, but worth knowing for the CV |
| TensorRT-LLM | Fast NVIDIA-only inference with a compile step per GPU and model. Not worth it until there is a final model to serve; vLLM first |
| NVIDIA NIM / Triton | Production serving. Out of scope for a showcase on free hardware |
| Hosted NVIDIA endpoints | Possible as a free-tier judge or simulator source, terms **(unverified)** |

Recommendation: HF + vLLM now. Revisit NVIDIA tooling only for a serving demo at the end, and
only if there is access to a GPU that justifies it.

## Compute plan (small first)
Goal: a proof of concept at small scale, then decide whether scaling is worth paying for (`ROADMAP.md`).

| Where | Use | Notes |
|---|---|---|
| Local RTX 5080 (16 GB) | Inference, evals, SFT and small RL runs | A 1 to 4B base with LoRA should fit in 16 GB **(unverified, measure)**. Colocated vLLM plus training on one 16 GB card is tight, so start with 1 to 2B for RL |
| Modal | First cloud option for runs that outgrow the card | Free credits and GPU pricing **(unverified)** |
| Kaggle notebooks | Backup free GPU | Session length and weekly quota **(unverified, check current limits)** |
| Paid provider | Only after the scale-up gate | Larger models; needs a cost estimate first |

Always: simulator, matcher and judge served separately from the model being trained (an API or a second
process), checkpoints pushed to the Hub often, and the base model small enough to iterate quickly.

## To decide
1. Base model family and size, 1 to 4B to fit 16 GB locally (needs a licence check; Apache-2.0 preferred).
2. Which free API or GPU source hosts the simulator, matcher and judge during RL.
3. Training tracker.
