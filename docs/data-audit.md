# Training-data audit (2026-11-03)

CPU-only audit, nothing was trained. Tokenizer: `Qwen/Qwen3.5-2B`, chat template with `enable_thinking=False`, exactly as `train.py::per_turn_examples` renders it.
Raw numbers: `docs/data-audit-stats.json`. Rendered examples with loss-masked and trained parts marked: `docs/data-audit-examples.md`.

Data audited
- **Triage v5**: `data/sft-claude-v5.jsonl` (1,148 episodes) and `data/sft-claude-v5-dev.jsonl` (160), from `casebank.py` (98 authored conditions, template expansion), branch `claude/project-thread-5wdfpm`.
- **GSM8K sanity SFT**: `data/sanity-rft.jsonl` on the Hub (`NTaylor/triage-gym-checkpoints`), 1,121 rejection-sampled episodes. SFT v2 is the same rows plus a final `Done.` turn (rendered from the code on `claude/project-thread-9ju9xx`, the v2 file itself was not fetched).

## Headline numbers

| | Triage v5 train | Triage v5 dev | GSM8K RFT |
|---|---|---|---|
| Episodes | 1,148 | 160 | 1,121 |
| Assistant turns (= SFT examples) | 11,480 | 1,600 | 3,439 |
| Distinct conditions / problems | **82** (14 episodes each) | 16 (10 each) | 716 problems |
| Tokens per episode (median, p5 to p95) | 1,444 (1,403 to 1,486) | 1,431 | 587 (523 to 716) |
| Trained tokens per episode (median) | 468 (452 to 493) | 465 | 93 (61 to 164) |
| Tokens per assistant turn (median / p95 / max) | 43 / 88 / 117 | 43 / 83 / 107 | 32 / 42 / 121 |
| Turns per episode | **exactly 10 for all** (9 `ask` + 1 `dispose`) | 10 | 2 to 9, mean 3.1 |
| Tool-call turns vs text turns | 100% / 0% | 100% / 0% | 100% / 0% |
| Turns with any reasoning or free text | **0** | 0 | **0** |
| Total trained tokens | **540k** | 75k | **112k** |
| Tokens the model reads per epoch (each turn re-reads its prefix) | 12.0M | 1.7M | 1.9M |
| Final message | tool result, **no closing assistant turn** | same | tool result (v1); `Done.` added in v2 |

Context overhead: the system prompt plus tool schemas is about 410 tokens in triage (about 183 in GSM8K), so on every triage example **only about 4.5% of the tokens processed carry loss** (540k of 12.0M).

Label balance (triage train): emergency 294, urgent 280, routine 294, self_care 280. Balanced, but the label is a pure function of the condition: all 82 conditions have exactly one level (21/20/21/20 conditions per class), so there are only about 20 independent examples per class.

## What the data looks like

Real renders are in `docs/data-audit-examples.md` (one emergency, one self_care, one GSM8K with its stop turn). Each trained turn is a bare `<tool_call>` block after an empty `<think></think>` that sits in the (masked) prompt. Example completion, 43 tokens:

```
<tool_call>
<function=ask>
<parameter=question>
How long has this been going on, and is it changing?
</parameter>
</function>
</tool_call><|im_end|>
```

## Diversity and duplication (triage v5)

- **36 distinct question strings in 10,332 `ask` calls** (0.35% distinct). Question 1 has 4 paraphrases. Each condition uses almost all 36 strings (mean 35.3 of 36 per condition), and only 6 are used by every one of the 82 conditions, so questions are **not chosen to suit the condition**: it is a generic 9-slot checklist in paraphrase. Whether they depend on earlier answers I only checked indirectly (no two episodes share a question sequence, so order and wording are shuffled).
- Every episode asks exactly **9 questions** (limit is 11) and then disposes. The model can never see "stop early because this is obviously an emergency" or "ask more because unclear".
- 82 distinct `advice` strings, one per condition, so the 14 episodes of a condition end with an identical string (and name the diagnosis).
- Patient openings: 981 unique of 1,148, but the 14 episodes per condition are recombinations of the same few clauses: 82% of a 400-episode sample have a near-duplicate (word 3-gram Jaccard above 0.7) elsewhere in the set. Patient replies: 1,999 unique of 10,332, about 33 distinct reply strings per condition.
- Persona: `plain` only. Teacher: all `claude-authored`. Dev conditions do not overlap train conditions (good), but dev is built the same way, so dev loss measures fit to the template, not skill.
- GSM8K: 716 problems, about 1.6 episodes each; tool-call-only, no explanation text.

## Comparison with typical SFT and agentic sets (figures from memory of public dataset cards, **unverified**, order of magnitude only)

| Dataset | Examples | Typical length | Reasoning content |
|---|---|---|---|
| Tulu 3 SFT mix | about 940k | a few hundred to about 1k tokens per response | Mixed; much CoT in math and code subsets |
| OpenThoughts / R1-distill traces | 114k up to 1M+ | about 5k to 15k tokens per sample | Long CoT is the point |
| s1K / LIMA-style small sets | 1k | long reasoning (s1K) or long answers (LIMA) | s1K yes, selected for difficulty and diversity |
| xLAM-60k / ToolACE | 60k / about 11k | short, mostly single-turn calls | Little or none, but wide: thousands of distinct APIs |
| AgentInstruct / AgentTuning | about 1.9k trajectories | multi-turn, a few thousand tokens | ReAct-style thought before every action |

Ours: 1.1k episodes and 540k trained tokens is a sensible size for a LoRA SFT of a 2B model (LIMA and s1K say 1k can be enough if the data is diverse). Turn lengths (43 tokens) are in line with tool-calling sets. Where it differs sharply: **reasoning is 0%** (agent sets carry a thought per action; distill sets are mostly thought), **diversity is 82 scenarios and 36 question strings** (tool-use sets vary the call content widely), and **every episode has the same shape**.

## Verdict (blunt)

The size and token lengths are fine. The content is not good training data for the goal. It teaches a tiny fixed script.

1. **It cannot teach "which questions to ask".** The questions are a condition-agnostic checklist of 9 topics in 4 paraphrases each. The headline skill of the project (adaptive questioning) is absent from the targets. The model learns "recite the checklist, then map the replies to a level".
2. **It cannot teach when to stop.** Exactly 9 asks, always. A model trained on it asks 9 questions for a cardiac arrest.
3. **Level is memorisable from the opening message.** 82 conditions, one label each, 14 recombinations per condition. Held-out generalisation will come from the base model's prior, not from this data, and over 3 epochs it overfits (consistent with the dev loss rising after checkpoint-240; dev loss here is in-template so it is a flattering measure).
4. **No reasoning anywhere**, in both sets, plus an empty think block in every prompt. The GSM8K result already shows the cost: base 70.9% with auto tool choice, SFT 43.7 to 44.3%. For triage the same effect (SFT removing reasoning) probably applies and was never measured with `tool_choice=auto`. The system prompt even tells the model it may reason before a call, but no example does.
5. **No closing assistant turn after `dispose`**, the same defect that made the GSM8K v1 model never stop. Rebuilt triage data needs one (or the rollout loop must stop on `dispose`).
6. **Template-authored, one author, one persona.** Style of the patient is `plain` only, so the robustness benchmark (odd phrasing, minimisation, long-winded patients) is not covered at all.

The GSM8K rows are fine as a pipeline test but were the wrong data for the question asked: they were sampled with forced tool calls, so they contain no reasoning and are shorter than the model's natural behaviour. Do not reuse them.

## What to change (coordinate with "Retrain triage model on larger set"; I have not duplicated its work)

1. Teacher episodes with free-text reasoning before every tool call (visible in the content field, trained), sampled with `tool_choice=auto`. Decide whether student inference runs thinking on or off, and render training the same way; do not feed empty think blocks if reasoning is in content.
2. Variable episode length driven by the case: emergencies should dispose after 2 to 4 questions, ambiguous cases ask more. Target turns per episode spread over 3 to 11, and check it with the same stats script.
3. Questions that respond to the previous answer and to the condition, authored or teacher-generated, not a fixed pool. Track "distinct question strings / total" and "distinct 5-grams" as a gate, aim well above 0.35%.
4. Many more conditions, not more paraphrases per condition: 82 is the real sample size. Several patient personas (terse, anxious, minimising, rambling). Keep levels balanced per condition source, and vary within-condition severity so the level is not a pure function of the condition.
5. Add the closing assistant turn after `dispose`.
6. Compute and gate on stats at build time: turns spread, % turns with reasoning, distinct questions, duplicate rate, trained-token share. This audit script is a starting point; I can turn it into `triage_gym/data_stats.py` with tests if you want (not done).
7. Re-run a base-model baseline with `tool_choice=auto` on the 60 held-out cases before judging any SFT result.

## Not checked

Triage v4/v3 and older SFT files; the GSM8K v2 file itself; whether Hub trace logs of the teacher runs contain reasoning text that was dropped when rows were built (worth checking, it would be free reasoning data); exact dataset-card figures for the comparison sets.
