# Roadmap

Each step ends with a review before the next starts.

## Strategy: prove it small, then decide whether to scale
Build and prove the whole pipeline at small scale first: small models (about 1 to 4B parameters,
LoRA), Niall's local RTX 5080 (16 GB) for inference and small training runs, and free tiers for the
rest. Only if the proof of concept looks worthwhile do we look at larger models on a paid cloud service.
That decision is a gate (stage 5), made on evidence from stages 3 and 4, not assumed.

Compute order: local 5080 first; Modal as the first cloud option to try; Kaggle notebooks as the backup
(quotas and credits **unverified**, see `docs/stack.md`).

## Stages
Each stage ends with a review before the next starts. Status as of 2026-10-23.

1. **Environment design** (done, in PR #1): case format, personas, episode loop, scoring. `docs/environment-design.md`
2. **Inspect harness** with the robustness axes (done, in PR #1).
3. **Baselines** (in progress): floor baselines done; prompted baselines with small and larger models
   need real model access (own thread). Fix the over-triage reward flaw first (`docs/baselines.md`),
   otherwise baseline numbers mean little. Add the tool-calling variant of the eval (`docs/trl-spike.md`).
4. **Small-scale training PoC** (groundwork done): SFT warm start on filtered episodes, then multi-turn
   RL with TRL on a 1 to 4B base, run locally or on a free GPU. Success means a measurable gain over the
   prompted baseline of the same model on the dev cases, with undertriage not worse, nothing more.
5. **Scale-up gate**: if stage 4 shows a real gain and the held-out run holds up, plan a larger model on
   a paid provider with a cost estimate first. If not, write up what was learned and stop.

## Work in flight (threads)
- This thread: environment, harness, TRL adapter, SFT data (PR #1).
- Free GPU rotation helper: job spec, quota ledger, Hub checkpoints, Kaggle launcher (its own branch).
- Cloud keys and prompted baselines (own thread).
Avoid duplicating these; ask before touching their files.

## Eventual goal: publish on Hugging Face
Share the work openly on the Hugging Face Hub rather than social media:
- **Models**: trained checkpoints with model cards (training data, eval results with log links,
  limitations, "research only, not for clinical use").
- **Datasets**: the synthetic case set (never the held-out set, and only sources whose licence allows it).
- **Space**: an interactive demo where you play a patient against the agent.
- **Blog posts**: write-ups of the environment, the robustness results and the RL training, as
  Hugging Face community articles.
