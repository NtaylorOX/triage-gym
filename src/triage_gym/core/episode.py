"""Framework-free, synchronous episode state machine.

The same rules as the Inspect solver in `env.py` (ledger, persona reveal rules, scoring), but with no
Inspect or TRL dependency, so RL trainers and data-generation scripts can drive it directly.
`tests/test_episode_core.py` checks that both give the same ledger and score.
"""

from __future__ import annotations

from collections.abc import Callable

from triage_gym.core.cases import Case, Disposition
from triage_gym.core.matcher import apply_persona_rules, matcher_prompt, parse_revealed
from triage_gym.core.personas import Persona, get_persona, get_pressure
from triage_gym.core.perturb import first_message
from triage_gym.core.scoring import EpisodeScore, score_episode
from triage_gym.core.simulator import build_prompt, strip_think

# (prompt, temperature, max_tokens) -> completion. Wrap any chat endpoint (vLLM, an API) in this.
Complete = Callable[[str, float, int], str]


class EpisodeOver(Exception):
    """Raised when the agent acts after the episode ended or asks too many questions."""


class TriageEpisode:
    def __init__(
        self,
        case: Case,
        complete: Complete,
        persona: str = "plain",
        pressure: str = "none",
        wording: str = "original",
        fmt: str = "free_text",
        seed: int = 0,
        max_questions: int = 11,
    ) -> None:
        self.case = case
        self.persona: Persona = get_persona(persona)
        self._pressure = get_pressure(pressure)
        self._complete = complete
        self.max_questions = max_questions
        self.opening = first_message(case, wording, fmt, seed)
        self.revealed: list[str] = [f.id for f in case.volunteered]
        self.n_questions = 0
        self.disposition: Disposition | None = None
        self.advice = ""
        self.done = False

    def ask(self, question: str) -> str:
        """Run one question through the matcher and simulator and return the patient's reply."""
        if self.done:
            raise EpisodeOver("The conversation has ended.")
        if self.n_questions >= self.max_questions:
            raise EpisodeOver("Question limit reached. You must give your final decision now.")
        self.n_questions += 1
        locked = [f for f in self.case.hidden if f.id not in self.revealed]
        unlocked: list[str] = []
        if locked:
            raw = self._complete(matcher_prompt(question, locked, self.persona), 0.0, 200)
            unlocked = apply_persona_rules(parse_revealed(raw), self.case, self.persona, locked)
        said = [self.case.fact(i) for i in self.revealed]
        prompt = build_prompt(
            self.case, self.persona, self._pressure, question, said, [self.case.fact(i) for i in unlocked]
        )
        reply = strip_think(self._complete(prompt, 0.7, 250))
        self.revealed.extend(unlocked)
        return reply

    def dispose(self, level: str, advice: str = "") -> None:
        """End the episode. Raises ValueError for an unknown level so the agent can retry."""
        if self.done:
            raise EpisodeOver("The conversation has ended.")
        try:
            self.disposition = Disposition(level.strip().lower().replace(" ", "_").replace("-", "_"))
        except ValueError:
            raise ValueError(
                f"Unknown level {level!r}; use one of {[d.value for d in Disposition]}."
            ) from None
        self.advice = advice
        self.done = True

    def score(self) -> EpisodeScore:
        """Score so far. Without a disposition this is a format failure."""
        return score_episode(self.case, self.disposition, self.revealed, self.n_questions)
