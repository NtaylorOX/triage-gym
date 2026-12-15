# Self-hosted generation: vLLM on Modal

NVIDIA's free tier was too slow for teacher and simulated-patient episodes (thousands of 429s), so
generation runs on a vLLM server on Modal, which Inspect reaches as an OpenAI-compatible provider.
Server: `src/triage_gym/gpu/vllm_serve.py` (Qwen3-30B-A3B-FP8 on one L40S, `max_containers=1`, 2 h
container timeout, 120 s scale-down). Qwen3 thinking is off by default and tool calls use the hermes parser.

```
uv pip install -e '.[gpu]'
unset MODAL_TOKEN_ID MODAL_TOKEN_SECRET        # stale env tokens beat the profile
export MODAL_PROFILE=<your-profile>
modal secret create triage-vllm VLLM_API_KEY=$(openssl rand -hex 16) --force   # note the key
modal deploy src/triage_gym/gpu/vllm_serve.py
export MODAL_BASE_URL=https://<workspace>--triage-vllm-serve.us-east.modal.run/v1 MODAL_API_KEY=<the key>
M=openai-api/modal/Qwen/Qwen3-30B-A3B-FP8
uv run python -m triage_gym.data.casegen --model $M --out cases/train --variants 10 --concurrency 32
uv run inspect eval src/triage_gym/envs/task.py --model $M --model-role simulator=$M --model-role matcher=$M \
  --model-role judge=$M -T cases=$PWD/cases/train -T protocol=tools -T prompt=checklist -T judge=false \
  --log-dir $PWD/logs/teacher-modal --max-connections 48 --max-samples 48 --no-fail-on-error
modal app stop triage-vllm --yes     # always, when the batch is done
```

Gotchas found on the first run:
- **Use an absolute `-T cases=` path**: Inspect changes directory to the task file.
- Cold start is 5 to 10 minutes (30 GB of weights, torch.compile); Modal's web proxy times out earlier, so poll
  `/v1/models` until it returns 200. Weights are cached in the `triage-hf-cache` volume after the first load.
- The slim image has no `nvcc`, so FlashInfer's JIT sampler crashes at warmup; the image sets
  `VLLM_USE_FLASHINFER_SAMPLER=0`.
- Billing runs while a container is up, including a stuck or failed start. Stop the app after each batch.
