# Prompted baselines on `dev` (reward v2)

One run only so far. 20 dev cases, 1 epoch, plain persona, no pressure, text protocol, `max_turns=12`.
Agent served by NVIDIA's hosted API (OpenAI-compatible, `openai-api/nvidia/...`); simulator, matcher and
judge are all `nvidia/nemotron-3.5-lightning-30b-a3b`. Logs are in `logs/` (git-ignored, so not committed).

| agent | prompt | reward | correct | undertriage | overtriage | red-flag recall | questions asked |
|---|---|---|---|---|---|---|---|
| gpt-oss-20b | zero_shot | -0.51 (se 0.32) | 0.50 | 0.45 | 0.05 | 0.42 | 7.95 |

Floor for comparison (`results/floor-baselines.md`, v2 reward): always-emergency 0.36, always-urgent -0.02.
So zero-shot gpt-oss-20b is below both of those floors on reward, mainly because it undertriages
9 of 20 cases. n=20 with one epoch means the standard errors are large; treat it as a first look only.

## Not run
- `checklist` prompt for gpt-oss-20b: started but did not finish; the hosted free tier was slow and
  rate-limited (429s), and it had not completed after about 50 minutes.
- Any second agent model (e.g. nemotron-3.5-lightning-30b-a3b), persona and pressure cells, and a
  judge swap. Nothing is claimed for these.

## Notes for reruns
- NVIDIA's `/v1/models` lists far more models than are served. When probed on 2026-10-23, only
  `openai/gpt-oss-20b`, `nvidia/nemotron-3.5-lightning-30b-a3b`, `nvidia/nemotron-3-ultra-550b-a55b`,
  `minimaxai/minimax-m3.1-flash`, `meta/muse-glimmer-30b` and `poolside/laguna-xs-2.1` answered a chat call
  (licences unchecked).
- The `openai/` Inspect provider fails (404, it uses the Responses API). Use `openai-api/nvidia/<model>`
  with `NVIDIA_BASE_URL=https://integrate.api.nvidia.com/v1` and `NVIDIA_API_KEY`, and add the OpenAI client
  with `uv run --with openai`. Keep `--max-connections` at 3 or lower to avoid 429 backoffs.
