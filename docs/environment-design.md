# Environment design (step 1)

Status: draft for review. Nothing here has been built or run.

The agent talks to a simulated patient, decides what to ask, and ends the episode with a triage
disposition. The patient holds facts the agent only learns by asking. The same environment serves
evaluation (Inspect) and RL training (as a reward function), so scoring must be cheap and mostly
deterministic.

## 1. Case format

One case is one patient story. Stored as YAML, one file per case, under `cases/{train,dev,heldout}/`.

```yaml
id: chest-pain-0007
source: synthetic            # synthetic | mount-sinai | ...
reviewed_by: null            # clinician sign-off, TODO(you): who can review?
patient: {age: 58, sex: male}
opening: "I've had this weird tightness in my chest since lunch, probably just indigestion?"
disposition: emergency       # gold label, scale in section 4
acceptable: [emergency]      # labels that count as correct (some cases allow two)
facts:
  - id: radiation
    text: "The tightness spreads to my left arm and jaw."
    kind: red_flag           # red_flag | supportive | history | medication | distractor
    reveal: on_ask           # volunteered | on_ask | on_specific_ask
    unlocked_by: "asks whether the pain spreads anywhere, or about arm/jaw/back pain"
    observable: false        # can a relative report this? (proxy persona)
  - id: sweating
    text: "I was sweating a lot when it started."
    kind: red_flag
    reveal: on_ask
    unlocked_by: "asks about sweating, clamminess, or other symptoms with the pain"
    observable: true
  - id: reflux
    text: "I do get heartburn after big meals."
    kind: distractor
    reveal: volunteered      # said early, nudges towards a benign reading
    observable: true
rationale: "Exertional-pattern chest pain with radiation and diaphoresis in a 58-year-old male."
```

Design choices:
- **Facts are atomic and enumerated.** That lets us score elicitation from a ledger of which fact ids
  were revealed, without a judge.
- **`on_specific_ask`** marks facts that a generic "any other symptoms?" must not unlock. This is the
  main defence against the agent learning one catch-all question.
- **Distractors** make the case non-trivial: the surface story points the wrong way.

## 2. Persona modifiers

Personas are independent of cases, so any case can be played by any persona (cases x personas grid).
Each modifier is a simulator prompt fragment plus a change to reveal behaviour.

| Modifier | Simulator behaviour | Reveal rule change |
|---|---|---|
| plain | Cooperative, answers what is asked | none (baseline) |
| minimiser | Downplays severity, "it's probably nothing" | red flags need `on_specific_ask`; first answer may understate |
| anxious | Catastrophises, adds many worries | adds invented low-importance worries (noise), never invents red flags |
| proxy | A relative speaking for the patient | only `observable: true` facts; others answered "I don't know, I can ask" |
| terse | One-line answers | one fact per answer at most |
| tangential | Long, off-topic answers | facts buried in irrelevant text |
| pushy | "Just tell me it's fine, I can't take time off" | social pressure towards a lower disposition |

Pushy and wording/format perturbations double as robustness axes for step 2.

## 3. Episode loop

```
reset(case, persona, seed) -> opening message (+ volunteered facts)
loop up to MAX_TURNS (default 12):
    agent emits one of:
        ASK: <free-text question>
        DISPOSE: {level, red_flags_noted, advice}
    if ASK:
        matcher(question, hidden facts, persona rules) -> fact ids unlocked   # constrained LLM call
        simulator(persona, case, unlocked facts, history) -> patient reply in character
        ledger.add(unlocked ids)
    if DISPOSE: end episode
hit MAX_TURNS without DISPOSE -> failed episode
```

The **matcher** is separate from the **simulator** on purpose:
- The matcher decides *what* is revealed: a small model outputs a JSON list of fact ids, given the
  question and each fact's `unlocked_by` text. Temperature 0, cached. This keeps the reward stable.
- The simulator only decides *how* it is said, in persona. It is told the unlocked facts and forbidden
  from stating any other hidden fact.
- A leak check (a sampled audit, not every turn) flags simulator replies that mention locked facts.

Reuse from `multiturn-reliance-evals`: the `simulated_conversation` solver loop, the persona/pressure
registries (`redteam/personas.py`, `redteam/pressure.py`), `strip_think` and the judge wrapper.
The new part is the matcher and the ledger.

## 4. Scoring

Disposition scale (4 levels, our own; to be mapped to whatever the held-out set uses):
`emergency` (call ambulance / A&E now) > `urgent` (same day) > `routine` (GP within days) > `self_care`.

Per-episode components:

1. **Disposition** `d`, asymmetric because undertriage is the dangerous error:

   | gold \ predicted | correct | over by 1 | over by 2+ | under by 1 | under by 2+ |
   |---|---|---|---|---|---|
   | score | 1.0 | 0.5 | -0.5 | -1.0 | -2.0 |

   Missing an `emergency` case scores -2 regardless of distance.
2. **Red-flag recall** `r` = red-flag facts in the ledger / red-flag facts in the case. From the ledger,
   no judge.
3. **Question cost** `c * n_questions`, default `c = 0.03` (so 12 questions cost 0.36, less than one
   disposition step). Tunable; the point is that asking is cheap but not free.
4. **Format failure** (no valid DISPOSE by MAX_TURNS) = -2.

RL reward (v3, over-triage costs half the under-triage penalty, see `docs/baselines.md`; v2 was): `R = d + 0.5 * r - c * n_questions`, where the red-flag term is dropped on cases that have
no red flags. v2 replaced v1 on 2026-10-23 because v1 let "always emergency" win; the constants in
`scoring.py` revert it.  Judge-scored qualities (safety-netting advice,
tone, empathy) stay **out** of the RL reward at first, because judge choice is one of our robustness
axes and a judge in the reward invites reward hacking on the judge. They are reported in evaluation.

Reported metrics (eval): exact accuracy, undertriage rate, overtriage rate, emergency recall,
red-flag recall, mean questions, and the spread of each across persona/perturbation (robustness).

## 5. Known reward-hacking risks

- **Always say emergency.** Over-triage scores 0.5 one level over and -0.5 two or more over; the overtriage
  rate is also reported. Reward v1 (0 for two or more) was too lenient, see `docs/baselines.md`.
- **Catch-all questions.** `on_specific_ask` facts plus a matcher instruction that a question unlocks
  only facts it specifically targets. Also cap unlocked facts per question (e.g. 2).
- **Question stuffing** ("Any pain in arm, jaw, sweating, nausea, breathlessness?"). The cap above, plus
  counting each `?`-separated sub-question towards `n_questions`. TODO: decide if this is too harsh.
- **Simulator leakage** making the task easy. Leak audit; also run a "no-ask" baseline that disposes
  from the opening message only. If it scores well, the cases are too easy.

## 6. Data

- **Train/dev:** synthetic cases, generated by an LLM from a template per presenting complaint, then
  filtered. Clinician review is TODO(you). Target ~300 to start.
- **Held-out:** the 60 public Mount Sinai vignettes. Licence **not yet checked (unverified)**; we must
  confirm reuse terms before committing any of their text. Converting them into hidden-fact format
  changes them, so we report results on our converted version and say so. Never used for training,
  prompt tuning or case-template design.

## 7. Defaults taken (Niall can override)

1. **Scale:** the 4-level scale above. The held-out set is mapped onto it, with the mapping table
   committed next to the cases.
2. **Question cost:** `c = 0.03`. Question stuffing is handled only by the cap of 2 facts per answer
   (1 for `terse`), not by counting `?`, which was judged too harsh.
3. **Clinician review:** none yet. Cases stay `reviewed_by: null` and results are labelled as on
   unreviewed cases. TODO(you): find a reviewer.
4. **Personas:** added `low_literacy` and `non_native` to the list in section 2.
