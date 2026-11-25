# Replication candidates for multi-turn RL

Date: 2026-11-19. Research only, nothing here was run by us.

**Why this doc exists.** We reproduced *single-turn* GRPO on GSM8K (base 70.9% to 80.0%, see `docs/sanity-gsm8k.md`).
That shows the trainer, vLLM weight sync and LoRA plumbing work. What is still unproven is *multi-turn* RL where the
model calls tools across several turns, ideally against a simulated user. Before trusting our own triage environment,
we replicate a published multi-turn result and compare against its numbers.

**Label convention.** Everything below was read from the linked pages on 2026-11-19 (README, paper, docs). Items marked
`(unverified)` could not be confirmed from a primary page. Numbers are the authors' own, not ours.

## Plain-English glossary

- **GRPO**: sample several answers per prompt, score each, push the model towards the above-average ones. No separate value model.
- **Multi-turn**: the model acts, the environment replies, repeat, and one reward arrives at the end of the episode.
- **Simulated patient**: a frozen LLM playing the patient, so the doctor model can practise asking questions.
- **SFT cold start**: a short supervised warm-up so the model already produces the right format before RL starts.
- **verl / RAGEN / ART / TRL**: RL training libraries. We use TRL, the others are alternatives.

## Clinical candidates

| | DoctorAgent-RL | Doctor-R1 | MediQ | DiagGym / DiagAgent |
|---|---|---|---|---|
| Paper | [arXiv 2505.19630](https://arxiv.org/abs/2505.19630) (ICASSP 2026 per the README) | [arXiv 2510.04284](https://arxiv.org/abs/2510.04284) (ICLR 2026) | [arXiv 2406.00922](https://arxiv.org/abs/2406.00922) (NeurIPS 2024) | [arXiv 2510.24654](https://arxiv.org/abs/2510.24654) |
| Code | [JarvisUSTC/DoctorAgent-RL](https://github.com/JarvisUSTC/DoctorAgent-RL), built on RAGEN + verl | [thu-unicorn/Doctor-R1](https://github.com/thu-unicorn/Doctor-R1), verl plugin | [stellalisy/MediQ](https://github.com/stellalisy/MediQ), benchmark and patient simulator only, no RL code | No code link found on the arXiv page |
| Licence | Apache-2.0 | MIT | CC BY 4.0 | n/a |
| Data | MTMedDialog: SFT and RL parquet files in the repo's `data/`. 8,086 train and 2,082 test samples, built from IMCS21, CHIP-MDCFNPC and MedDG then translated. **Dataset licence not stated**; upstream licences need checking | Weights public ([HF](https://huggingface.co/unicornftk/Doctor-R1)). Training dialogues (100k simulated, KaMed-based) not confirmed public `(unverified)` | Dev data in repo `data/` (`all_dev_good.jsonl`) | Built on MIMIC-IV (credentialed access), so not usable by us |
| Model | Qwen2.5-7B-Instruct doctor, Qwen2.5-7B-Instruct patient | Qwen3-8B doctor, Qwen3-8B patient | none trained | about 7B `(unverified)` |
| Compute | 8x A100 80GB, GPU hours not reported | 7x A100 80GB, about 4,000 s per step for the full method, 1 epoch | n/a | not stated |
| Headline | Diagnosis avg 58.9 vs GPT-4o 52.6 and Qwen2.5-7B base 47.3. Recommendation avg 48.9 vs GPT-4o 46.3. Ablation: removing RL costs 6.5%, removing SFT costs 5.5% | HealthBench 36.29 vs 33.16 best open 32B+ model. MAQuE accuracy 60.0 | Asking questions without calibration lowers accuracy 11.3% relative. Confidence estimation recovers it | +11.2% diagnostic accuracy, +17.6% exam-recommendation F1 (v2 abstract) |
| Conversation framing | **Plain text with tags, inconsistent in the code.** Checked in [`ragen/env/medical_consultation/env.py`](https://github.com/JarvisUSTC/DoctorAgent-RL/blob/main/ragen/env/medical_consultation/env.py) (no line numbers available to me): format-error message `Please strictly follow the format: <think>[Thinking]</think><answer>[Question]</answer>`, so a question goes inside `<answer>`. Diagnosis is parsed by regex `Diagnosis[:：](.*?)(?=Recommendation[:：]|$)`, and `step()` separately expects `<diagnosis>` tags. No `ask` tool | **Not determined.** README says nothing about format; the paper (Sec. 3.1, via a fetch summary) calls the action "an utterance". Prompts and parser in `verl/interactions` were not opened | **Not confirmed.** Paper says the model generates "an atomic question" or an answer, with the choice implicit. Prompt format (appendix B.2) and code not opened | Not confirmed (paper abstract only) |
| Reproduce at 1.7B on T4s or a 5090? | **Medium to hard.** Recipe is simple (small F1-based reward, random 2 to 10 turn budget, GRPO lr 1e-6, group size 8, KL 0.001), but their stack is verl/RAGEN, not TRL. We would port the environment to TRL and swap both models to Qwen3-1.7B. Absolute numbers will not match, only the shape (SFT-only vs SFT+RL) | **Not feasible.** 8B, 7 A100s, heavy experience-retrieval module | Not RL. Useful later as an *evaluation* set for question asking | Not feasible (no code, restricted data) |

Other works surfaced by search but **not opened or verified**: a psychiatric-intake GRPO paper (arXiv 2610.40476), ResidencyRL
(arXiv 2608.07418, the search snippet itself looked unreliable), TrustMed-RL (arXiv 2610.04387), and MedAgentSim (simulation
framework, not an RL recipe). Treat as leads only.

Caveat on DoctorAgent-RL: the paper's reward text and its Figure 11 prompt list different reward values, and the 0 to 100
scores are LLM-judged similarity (Qwen2.5-32B judge). A small model with a different judge will not reproduce 58.9.

## How is the conversation framed: chat, `ask` tool, or tags?

What was actually checked, and how:

| Claim | Evidence | Status |
|---|---|---|
| DoctorAgent-RL asks inside `<answer>` tags after `<think>` | `env.py` in the repo, error string `Please strictly follow the format: <think>[Thinking]</think><answer>[Question]</answer>` | Read in the code (via a fetch tool, not line-cited) |
| DoctorAgent-RL diagnosis is `Diagnosis:` / `Recommendation:` text | Same file, regex `Diagnosis[:：](.*?)(?=Recommendation[:：]|$)`. The code also has a `<diagnosis>` tag path in `step()`, so the repo is internally inconsistent | Read in the code |
| Paper's Figure 11 prompt uses `Question:` labels | A fetch-tool summary of the paper's HTML, not quoted by me from the figure | Unverified, and the code contradicts it for questions |
| Doctor-R1 uses plain utterances | Only the paper phrase "an utterance" (Sec. 3.1, via summary). README has nothing on format. Prompts in `verl/interactions` not opened | **Inferred, unconfirmed** |
| MediQ uses plain text | Paper says the model produces "an atomic question" or an answer. Appendix prompts and code not opened | **Partly unconfirmed** |
| MUA-RL mixes user text and tool calls | Secondary summary at [emergentmind](https://www.emergentmind.com/topics/mua-rl): "Emit a textual message" to the user, or "Invoke a DB tool" with JSON arguments. Paper is [arXiv 2508.18669](https://arxiv.org/abs/2508.18669), not opened | Secondary source only |
| ARTIST uses plain tags | A search-result snippet only | Unverified |
| TRL Wordle uses a `guess` tool | TRL docs page, read directly | Verified |
| "Nobody has compared tool vs tags" | Absence of results from one search plus the papers' ablations I read. DoctorAgent-RL's ablations vary SFT, RL and turn budget, not format. MediQ compares *decision prompts* (implicit, binary, scale, rationale) | **Absence of evidence, not proof** |

So the earlier line that "none of the clinical works use an `ask` tool" was an inference from not finding one, and
only DoctorAgent-RL's code was checked. Open Doctor-R1's `verl/interactions` and MediQ's code before relying on it.

**Why it matters for us.** A tool framing makes ask vs. diagnose unambiguous to parse and lets TRL mask tool output, but
the 1.7B model must learn a schema. Tags need a strict parser and a format penalty. Porting DoctorAgent-RL to `ask`/`decide`
tools changes its setup, so run one arm in its original format first if we want a clean comparison.

## How DoctorAgent-RL keeps episodes short (read 2026-11-25 in the paper and repo)

- **SFT first, then GRPO.** SFT on 1,000 dialogues whose doctor questions DeepSeek-V3 augmented with short structured
  reasoning (paper Sec 4.2; the README says the data was made by prompting DeepSeek-V3 for "the thinking process"). LoRA
  rank 64, lr 1e-4, 3 epochs, cutoff 6,784 tokens (`sft/finetune_lora_med.sh`). Then GRPO from that checkpoint.
  Ablation: no SFT costs 5.5%, no RL costs 6.5%.
- **Short replies.** The RL script sets `max_response_length=256` and `max_obs_length=256`. In the code I read,
  `generation.py` never uses `max_response_length`, so I could not confirm where or whether it caps one reply.
- **Bounded turns.** Each episode draws a budget of 2 to 10 turns (`random.randint(2, 10)` in `reset`); the doctor sees
  `Turn n/max`. No decision when the budget runs out ends the episode with reward -5. A bad format, a repeated question
  or two questions at once cost -2 each.
- **No length penalty and no truncation handling** were found. `no_think_rl` (a `generation.py` flag) replaces the reply
  with a bare `<answer>` and drops the thinking from what is trained on; where it is set was not found.
- Our difference: `max_completion_length` here is the whole episode, and TRL masks truncated episodes, so a cut-off episode
  teaches nothing. `configs/run-kaggle-t4x2-grpo-short.yaml` copies the budget, the reminder and "no decision is punished"
  (`mask_truncated: false`). It is written, not run. TRL cannot cap a single reply, so the per-reply cap only applies to the dev evals.

## General multi-turn tool-RL recipes with public code

| | What it is | Licence | Small-scale fit |
|---|---|---|---|
| [TRL OpenEnv Wordle example](https://huggingface.co/docs/trl/en/openenv) (`examples/grpo_wordle`) | `GRPOTrainer(environment_factory=...)`, the trainer runs the tool-calling loop itself. Qwen3-1.7B, 1,000-game SFT warm-up then 150 GRPO steps. Wordle env is a hosted or Docker TextArena server | TRL is Apache-2.0 `(unverified, not opened)` | **Best.** Same trainer, same model family and size as ours. Docs report 150 steps took about 2 h 15 min on one A100 80GB (colocated vLLM) |
| [verl multi-turn](https://verl.readthedocs.io/en/latest/sglang_multiturn/multiturn.html) | Tool-calling multi-turn rollouts with SGLang, custom `BaseTool` classes | `(unverified)` | Powerful but a different stack, and the docs give no hardware figures |
| [RAGEN](https://github.com/mll-lab-nu/RAGEN) | StarPO multi-turn RL, built-in Sokoban, FrozenLake, WebShop etc. About 2.8k stars | MIT | Paper used Qwen2.5-0.5B on Sokoban and FrozenLake. Python 3.12, hardware not stated. Known instability ("Echo Trap") |
| [OpenPipe ART](https://github.com/OpenPipe/ART) | GRPO for multi-step agents, client/server, Colab notebooks (email agent, 2048, tic-tac-toe on Qwen2.5-3B). About 10.9k stars | Apache-2.0 | Fine for 3B, but it replaces our trainer rather than testing it |

## Recommendation

**1. First: TRL Wordle with Qwen3-1.7B (a plumbing test, about a day).**
It uses the exact trainer path our triage environment will use (`environment_factory`, tool masking, multi-turn loop, vLLM
rollouts) at our model size, so a pass means the multi-turn machinery works.
Expected result from the TRL docs (greedy, same 30 words, one run per model): base 0/30 wins, after SFT 10/30 (two other SFT
runs gave 10 and 13), after SFT + GRPO 20/30, invalid guesses 41 down to 3. Success for us: SFT-to-GRPO gain of roughly +7 or
more wins out of 30, and invalid guesses collapsing. It has no simulated user, so it does not prove that part.
Risks: the docs' timing is on an A100 80GB, so T4s (16 GB, no bf16, slower) will need fewer generations and shorter
completions, and the Wordle server needs local Docker or a duplicated HF Space with raised concurrency. The 5090 is the more
natural home.

**2. Second: DoctorAgent-RL recipe ported to TRL at 1.7B (tests the simulated-patient loop).**
Use their public MTMedDialog SFT and RL files, a frozen small Qwen as patient, their F1 reward and random turn budget.
Compare SFT-only against SFT + RL on their test split, plus their no-SFT ablation. Expected comparison is the *direction and
rough size* of the gaps (RL on top of SFT worth about 6.5% on their average score), not their absolute 58.9. Before using
the data, check the licences of the three upstream corpora and the missing dataset licence, and keep the data private to
this repo until then. Judge model for scoring must be pinned and logged.

**Skip for now:** Doctor-R1 (too big), DiagGym (no code, MIMIC access), MediQ as a trainer (no RL code), but keep MediQ's
benchmark in mind as a later question-asking evaluation.

## Open questions for Niall

- Is a Docker-hosted TextArena server acceptable on the 5090 machine, or do we want the env in-process? (Affects step 1 only.)
- Should step 2 be gated on step 1 passing? Suggested: yes.
