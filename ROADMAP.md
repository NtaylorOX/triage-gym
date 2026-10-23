# Roadmap

Each step ends with a review before the next starts.

1. **Environment design note**: case format, personas, episode loop, scoring. (`docs/environment-design.md`)
2. **Inspect harness** with the robustness axes: wording, format, social pressure, persona, judge choice.
3. **Prompted baselines**: open-weight and API models, plus a no-ask baseline.
4. **Training** (stack proposal in `docs/stack.md`): SFT warm start, then multi-turn RL against the simulated patients, on free or cheap GPUs.

## Eventual goal: publish on Hugging Face
Share the work openly on the Hugging Face Hub rather than social media:
- **Models**: trained checkpoints with model cards (training data, eval results with log links,
  limitations, "research only, not for clinical use").
- **Datasets**: the synthetic case set (never the held-out set, and only sources whose licence allows it).
- **Space**: an interactive demo where you play a patient against the agent.
- **Blog posts**: write-ups of the environment, the robustness results and the RL training, as
  Hugging Face community articles.
