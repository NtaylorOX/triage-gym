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

## Open risk: multi-turn RL support
Our episode is multi-turn with a simulated patient in the loop. How well TRL handles multi-turn
environment rollouts, and with which versions of vLLM, changes quickly **(unverified)**. Before step 4,
spend a short spike checking the current docs and examples. Fallback: a small custom rollout loop that
uses vLLM for sampling and TRL only for the optimiser step.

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

## Hardware assumptions
Free options rotate (Kaggle, Colab, Lightning, Modal credits) and offer one 16 GB-class GPU for hours at
a time **(unverified, check current quotas)**. So: a base model of about 1 to 4 billion parameters with
LoRA, a simulator, matcher and judge served separately (API or a second session), and checkpoints
pushed to the Hub often because sessions end without warning.

## To decide
1. Base model family and size (needs a licence check; Apache-2.0 preferred).
2. Which free API or GPU source hosts the simulator, matcher and judge during RL.
3. Training tracker.
