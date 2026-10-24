# Generation on Modal (2026-10-24)

Qwen3-30B-A3B-FP8 on one L40S via vLLM (`docs/vllm-modal.md`). Unvalidated synthetic data; the model is
teacher, simulated patient and matcher at once. Inspect logs are in `logs/teacher-modal/` (git-ignored, not committed).

| Step | Result |
|---|---|
| Throughput, 64 concurrent short chats | 1,436 tok/s (15,588 tokens in 10.9 s) |
| `casegen`, 300 requests | 108 new cases kept (157 total, 51% of requests pass the checks), 2 min 15 s |
| Teacher episodes, persona plain, 157 cases | 2 min 7 s; mean reward 0.77, disposition correct 0.77, red-flag recall 0.81, 6.9 questions |
| Teacher episodes, persona minimiser, 2 epochs, 157 cases | 4 min 38 s (summary lines not captured; see the log) |
| SFT data (`--style tool_calls`) | 136 train episodes from 126 cases, 49 val episodes from 31 cases (`data/sft-modal.*.jsonl`) |

Cost: the GPU was up for roughly 1.2 h in total (first start failed on the FlashInfer/nvcc error and billed while
loading, then three redeploys). At $1.95/h with the 1.25 margin that is about $3 (estimate from uptime, not read from
Modal's billing page). Cold starts dominated; the generation itself was about 10 GPU-minutes.
Held-out cases were not touched.
