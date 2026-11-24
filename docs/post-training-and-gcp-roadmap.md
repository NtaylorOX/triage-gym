# Roadmap: post-training phase and a GCP track

Status: proposal for review, written 2026-11-16. Nothing here has been run. Prices, quotas and product names are from third-party
snippets and Google pages seen through search, so they are all **(unverified)** until checked on the primary page. Re-check before spending.

Where we are: the stack is proven on GSM8K (GRPO from the base model gave +9 points with auto tool choice), and the triage SFT data is
being rebuilt because the v5 set is a fixed script (`docs/experiment-log.md`, entries 18 to 22). This doc covers what comes after SFT, and a
parallel cloud track that makes the project useful as a cloud AI/ML engineer portfolio.

Standing rules that apply to everything below: never force `tool_choice` in evals or data generation, serve with vLLM, keep the sealed
held-out set sealed, report under-triage next to reward, Modal stays under the $30/month free credit, and every number links to a log.

## Part 1. Post-training phase

Order matters: each stage needs the one before it to be trustworthy.

| Stage | What | Done when |
|---|---|---|
| A. SFT that works | Rebuilt data (teacher with reasoning, more conditions, episodes that vary in length). LoRA on Qwen3.5-2B, stop on dev loss and a task metric. | Held-out reward and under-triage beat the prompted base model of the same size. |
| B. Preference tuning (DPO) | Pairs from the same cases: a gated episode against one that under-triages or skips a red flag. DPO means training the model to prefer the good answer in each pair, with no reward model. | Under-triage falls without the agent asking more questions than needed. |
| C. RL (GRPO) against simulated patients | Each rollout is one episode, reward is `scoring.py`. GRPO samples several attempts per case and pushes up the ones that scored above the group average. Mix patient personas. KL penalty to the SFT model, hard turn cap. Filter cases to ones with mixed pass rates, as on GSM8K. | Dev reward up over several seeds, under-triage not worse, no collapse to always-urgent or to skipping questions. |
| D. Evaluate with the robustness benchmark | Re-run the sealed held-out, the low-acuity controls, and the robustness axes (persona, perturbation, minimised openings). One full logged run per model, several seeds, standard errors. | A results file per model, linked from its model card. |
| E. Interpretability | Compare base, SFT and RL models: which layers and features change when the agent decides to ask about a red flag or to escalate. Candidate tools: Qwen's SAEs (sparse autoencoders, which split activations into readable features) for the 2B base, linear probes on "red flag known" and "decision", and activation patching on the under-triage failures. Choose after stage C so there is a real behaviour to explain. | One written finding with a figure, labelled as exploratory, plus the code. |
| F. App | A Hugging Face Space where you play the patient against the agent, with the model's questions, what it has learned so far, and the final level shown. Research-artefact banner, not medical advice. A second, production-style deployment of the same app is the GCP track below. | Demo works on the free tier; every screen says research only. |

Things we will not skip: SFT gate on the held-out set after every data change; a log entry per experiment; a check that RL did not just
learn the simulator's quirks (swap the simulator or matcher model for one eval).

### Where the hardware goes
- Local RTX 5080 (16 GB), then the 5090 (32 GB) when it arrives: evals, vLLM serving, SFT, small GRPO runs. The 5090 should let vLLM and
  the trainer share one card for a 2B model, which the 5080 could not do comfortably (to measure, not assume).
- Modal: fast iteration, with the $25 launcher guard and the real total checked with `modal billing summary`.
- GCP (below): every training stage (SFT, DPO, GRPO) is also run there, on purpose, even where it duplicates a Modal or local run. The
  point is hands-on cloud experience. It uses the same container images and job spec, so it is a launcher change and not a rewrite.
  Modal and local runs stay the quick way to try an idea; GCP runs are the repeat of what already worked, so debugging happens cheaply first.

## Part 2. GCP track (a few hundred CHF, aimed at a cloud AI/ML engineer CV)

Goal: show that the same project can be trained, served, wired into an agent and operated on a major cloud, with costs under control.
All training stages are repeated on GCP for the experience, so the budget is split between training, serving and the MLOps pieces.

### Budget and safety first (do this before anything else)
- New billing account or project dedicated to this, with a **budget alert** at 25%, 50%, 90% and 100% of, say, CHF 250. Alerts only warn;
  they do not stop spend.
- A budget alert wired to a Pub/Sub topic and a small Cloud Function that disables billing on the project at 100%. This is the real brake
  and is itself a good CV item. Disabling billing stops services, so test it on a throwaway project.
- Quotas: leave GPU quotas at the default (often zero) and request only what each step needs. Low quotas are a free safety net.
- Labels on every resource (`project=triage-gym`, `stage=...`) so the billing export to BigQuery can show spend per step.
- **Free credit (decided: use a fresh Google account, one time).** Google's free trial gives new Cloud customers a credit for a limited
  period **(unverified: amount, length, and eligibility, check at cloud.google.com/free)**. Use a new account that has never started a
  trial, and do it only when step 1 is ready, since the clock starts at sign-up. Two cautions, both unverified: the trial normally needs a
  payment card, and trial accounts have historically been restricted from GPUs until upgraded to a paid account, which ends the free
  credit's protection of the budget. Do not plan on creating further accounts to get more credit, which Google's terms may not allow. Treat
  the credit as a bonus and the CHF 250 cap as the real plan.
- Keep the repo's code and images account-agnostic (project id as a variable) so moving between projects or accounts is a config change.
- Region: pick `europe-west4` or `europe-west1` for latency from Switzerland, but check GPU availability and price there first, since
  `us-central1` is often cheaper **(unverified)**. Data is synthetic, so location is not a compliance issue. No patient data ever.

### Steps, in order

| # | Step | What you learn | Rough cost (unverified) |
|---|---|---|---|
| 0 | Project, billing export to BigQuery, budgets, kill switch, `gcloud` and Terraform skeleton | Cloud setup, IAM, cost control | ~0 |
| 1 | Artifact Registry: push the training and vLLM images; Cloud Build builds them. Model weights in a Cloud Storage bucket (or pulled from the Hub) | Containers, registries, service accounts | CHF 1 to 5 |
| 2 | **Vertex AI custom training job**: run the existing SFT config as a containerised job on one L4 or A100, with a Spot (preemptible) GPU and checkpoints written to Storage so a preemption can resume | Custom jobs, spot GPUs, checkpoint and resume | SFT on a 2B model: ~CHF 2 to 15 |
| 3 | **DPO** (stage B) as the same kind of job, then a sweep of a few settings with Vertex's hyperparameter tuning | Parameterised jobs, tuning | CHF 10 to 25 |
| 4 | **GRPO** (stage C) on an A100 or similar, repeating a recipe that already worked on Modal. Keep vLLM rollouts and the trainer on one machine first. Tracking with Vertex Experiments or MLflow | Longer jobs, GPU memory planning, tracking | CHF 40 to 90 for two to three 2 to 4 h runs |
| 5 | **Hosting**, two ways, compared on cost and latency (see below) | Serving trade-offs, the part interviewers ask about | CHF 10 to 40 |
| 6 | **Agent integration**: the triage agent as a tool or sub-agent inside an Agent Development Kit (ADK) app, with Gemini as the front-door agent | Agent frameworks, tool calling, A2A/MCP-style interop | CHF 5 to 20 (Gemini tokens) |
| 7 | **MLOps**: a Vertex AI pipeline (data check, train, eval, register, deploy), model registry, monitoring | Pipelines and the production loop | CHF 10 to 30 |
| 8 | Write-up: architecture diagram, cost table with real numbers, what went wrong | The portfolio artefact | 0 |

Total if run carefully: roughly CHF 130 to 250, so the CHF 250 cap is tight once training is fully duplicated. If it gets tight, in order:
shorten the GRPO runs, use L4 or smaller cards for SFT and DPO, and skip the Vertex endpoint comparison. These are my estimates from
listed prices, not measurements; replace them with real bills in the write-up.

### Training on Vertex AI
- A **custom job** is a container plus a machine spec. Vertex starts the machine, runs your container, and shuts it down. That matches our
  existing `triage_gym.training.train` entry point, so the container is the main work.
- **Spot** GPUs are spare capacity at a large discount that Google can take back at short notice. Vertex bills Spot at Compute Engine Spot
  rates plus a Vertex management fee **(unverified)**. Our trainers must save checkpoints often and resume, which we already do for Modal and Kaggle.
- Start with the smallest card that fits (L4 24 GB for LoRA SFT and DPO of a 2B model); only use A100 or H100 for GRPO. Each training stage is a Vertex custom job from the same container, with the stage chosen by the config. Listed on-demand prices
  seen in third-party guides: L4 about $0.64/h, A100 40 GB about $2.9/h plus about $0.44/h fee, H100 about $10 to 12/h all in **(unverified,
  sources disagree)**. Compare with Modal before choosing; Modal is likely simpler and cheaper for pure training, so this step is for the skill, not the saving.
- Also worth knowing: Dynamic Workload Scheduler Flex-Start, a cheaper queue-based way to get high-end GPUs for a bounded run **(unverified)**.

### Hosting: Vertex endpoint vs Cloud Run with GPU
Same model, same vLLM container, two places to run it.

| | Vertex AI endpoint | Cloud Run with a GPU |
|---|---|---|
| What it is | Managed model hosting with a model registry, autoscaling, traffic splitting and built-in monitoring | A serverless container that can have a GPU attached |
| Scale to zero | Usually keeps at least one replica running **(unverified)**, so it bills while idle | Yes; a GPU instance starts in about 5 seconds per Google **(unverified)**, so a demo costs nothing when idle |
| Price shape | Hourly per replica | Per second while an instance is up. Listed L4 about $0.00019/s (about $0.67/h) and RTX PRO 6000 about $0.00037/s **(unverified)** |
| Good for | The "production MLOps" story | A cheap demo behind the Space or the agent |
| Risk | An idle endpoint left on burns the budget | Cold start must load model weights; keep the model small or bake it into the image |

Plan: deploy to **Cloud Run first** (cheap, and scale-to-zero protects the budget), then deploy a Vertex endpoint for a short, timed
comparison and **delete it the same day**. Put the numbers in the write-up: cold start time, time to first token, cost per 1,000 episodes.
Serving stays vLLM in both. Keep an authentication layer on the endpoint, since a public GPU endpoint is a cost and abuse risk. Add a per-day request cap.

### Agent integration
- **ADK** (Agent Development Kit) is Google's open-source agent framework; **Vertex AI Agent Builder / Agent Engine** is the managed place
  to run an ADK agent **(unverified, product names have been changing, check the current docs)**.
- Design: a Gemini agent talks to the user and calls our fine-tuned triage model as a tool (the model is the specialist that decides which
  questions to ask and what level to give). This answers the "how does a small fine-tuned model sit inside a larger agent" question and
  shows Gemini interop without making Gemini the triage brain.
- **MCP is in scope.** Expose the triage agent over **MCP** (Model Context Protocol, a standard way for agents to call tools) so the same agent works from
  ADK, Claude and anything else; this also fits the robustness benchmark, since another system's agent can be scored through the same interface.
- Guardrails to include: a fixed disclaimer, a hard rule that high-risk answers say to seek urgent care, and every run traced.
- Cost control: use a small Gemini tier for the front agent and log tokens per conversation.

### MLOps pieces
- **Artifact Registry** for images and (optionally) model artefacts; **Cloud Storage** for checkpoints and results.
- **Vertex AI Pipelines** (Kubeflow-style steps): build data, check the gate, train, evaluate on dev, register, deploy only if the gate passes.
  Run it a handful of times, since pipeline runs have small overheads.
- **Monitoring**: Cloud Logging and Cloud Monitoring dashboards for latency, errors and cost; request/response logging to BigQuery with
  synthetic inputs only; a simple drift check on question counts and level mix.
- **Infrastructure as code**: Terraform for all of it (written, `terraform validate`, plan read, only then applied). Same rule as the other repos: never apply an unread plan.

### CV framing (only what we actually do)
Container build and registry, Spot training with resume, endpoint comparison with measured cost, an agent integrated through ADK and MCP,
a pipeline with an evaluation gate, budget kill switch, Terraform. Write only what was run; mark anything only written. Consider the Google
Cloud Professional ML Engineer exam material as a reading list **(unverified)**, and decide separately whether to sit it.

## Proposed order and parallelism
1. Now: finish stage A (data rebuild and SFT) on Modal and locally. GCP step 0 (budget, kill switch, Terraform) can start in parallel since it costs nothing, using your existing account. Do not sign up for the free trial yet.
2. When one SFT config is stable: sign up the fresh account, then GCP steps 1 to 2 so the container is the real one.
3. Each later stage (DPO, GRPO) runs on Modal or local first to find a working recipe, then on GCP (steps 3 and 4).
4. Stage D, E, F as models land; GCP steps 5 to 7 use the best model so far.
5. Gate before any larger-model plan (ROADMAP stage 5): evidence from C and D, and the real GCP spend so far.

## Decisions (made 2026-11-16)
1. Cap CHF 250, with a fresh Google account for the free trial when the time comes (caveats above). Reconsider the cap after steps 2 and 3 show real costs.
2. Region: a European one (`europe-west4` or `europe-west1`), after checking GPU availability and price.
3. All training stages (SFT, DPO, GRPO) also run on GCP, even where this duplicates Modal or local runs.
4. MCP-exposed triage tool is in scope.

## Sources (unverified, re-check)
- Vertex AI pricing page: https://cloud.google.com/vertex-ai/pricing
- Cloud Run GPU docs: https://docs.cloud.google.com/run/docs/configuring/services/gpu
- Cloud Run GPU announcement: https://cloud.google.com/blog/products/serverless/cloud-run-supports-nvidia-rtx-6000-pro-gpus-for-ai-workloads
- Third-party price summary: https://www.nops.io/blog/vertex-ai-pricing/
