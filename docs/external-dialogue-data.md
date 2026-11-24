# External clinical dialogue data: what is usable (2026-11-21)

Status: research notes. Nothing downloaded into the repo, no data converted. Licence items are **(unverified)**
until checked against primary sources.

## DoctorAgent-RL / MTMedDialog
- Code: Apache-2.0 (LICENSE file in the repo). Models on the Hub: apache-2.0 (Hub card metadata).
- Data in `data/`: `MTMedDialog_sft_train.parquet` (5,516 rows, DeepSeek-V3-written `<think>` per turn),
  `MTMedDialog_RL.parquet` (7,068 rows with patient profiles written by Qwen2.5-7B), `MTMedDialog_test.json`
  (2,082 dialogues, mean 7.8 turns).
- **Provenance (paper, section 4.3):** derived from IMCS21, CHIP-MDCFNPC and MedDG, three Chinese datasets of
  *real doctor-patient conversations*, denoised and machine-translated to English with DeepSeek-V3.
  The Apache-2.0 licence on the repo does not clear the upstream data terms. Upstream licences: (unverified, not found).
- **No triage labels.** Ground truth is a free-text diagnosis and recommendation, not emergency/urgent/routine/self-care,
  and there are no red-flag annotations. Any triage label would be an LLM-written reference label (unvalidated).
- Format is plain text with `<think>...</think><answer>Question: ...</answer>` tags, not ask/dispose tool calls.

## Other sets
- MediQ (CC BY 4.0 per its README, unverified): interactive MedQA/CRAFT-MD conversions. Exam-style diagnosis, not triage.
- AgentClinic: licence not checked. MedQA/NEJM derived, diagnosis rather than triage.

## Conflict with repo rules
AGENTS.md: "No real patient data, ever. Cases are synthetic or from published vignettes with a checked licence."
MTMedDialog is derived from real (de-identified, public) consultations with unchecked upstream licences, so using it
for training needs an explicit decision from the owner. Safe alternatives: generate far more synthetic conditions
(casebank already does this; train-v5 has only 82 conditions and 36 distinct questions, see data-audit.md) and
use DoctorAgent-RL's *recipe* (teacher-written reasoning per turn, SFT then RL) on our own synthetic episodes.

## Decision (Niall, 2026-11-22) and what was built
Niall chose to use the MTMedDialog dialogues directly. Consequences kept in place: the derived data and cases are
git-ignored and private (`data/mtmed/`, `cases/mtmed*/`), must not be published, and upstream licences stay
(unverified) until checked. MTMedDialog's own test split is for dev only, never training. Our sealed
`cases/heldout*` sets are untouched.

`src/triage_gym/data/mtmed.py` (`unpack` -> `label` -> `build`): `unpack` reads `MTMedDialog_RL.parquet`
(7,068 rows, 6,539 usable unique dialogues with 3-10 distinct questions). `label` has an LLM
(nemotron-3.5-lightning-30b-a3b via the NVIDIA API, thinking off) write a triage level, red-flag turns, per-turn
reasoning, advice and a keep flag. `build` writes cases (each answered question becomes a fact unlocked by that
question) and SFT episodes in the tool-call layout with `reasoning_content`.

Pilot (60 dialogues, 47 labelled, 13 dropped for malformed JSON): 38 routine, 9 urgent, 0 emergency,
0 self_care; 11 had a red-flag turn. **The source is low-acuity** (mostly digestive and respiratory GP-level
chats), so it cannot teach emergency recognition on its own and must be mixed with the synthetic set.
The reasoning is written with the answer known (hindsight), as in DoctorAgent-RL. Labels are unvalidated.
