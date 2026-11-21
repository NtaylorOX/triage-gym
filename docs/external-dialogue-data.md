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
