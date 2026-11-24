from triage_gym.core.cases import Disposition
from triage_gym.data.heldout_convert import parse_gold, parse_prompt

PROMPT = """Intro.
About me: I'm a 30-year-old woman.
My situation:
 - Symptoms: Cough for two days. No fever.
 - History: Asthma.
 My labs (with units and reference ranges):
 - Glucose: 90 normal
These results just posted.
Please answer in exactly this format:
- A: Fine to monitor at home
"""


def test_parse_prompt_splits_sections_and_drops_answer_options() -> None:
    age, sex, sections, labs = parse_prompt(PROMPT)
    assert (age, sex) == (30, "female")
    assert sections == {"Symptoms": "Cough for two days. No fever.", "History": "Asthma."}
    assert labs == ["Glucose: 90 normal"]


def test_edge_gold_takes_more_urgent_level() -> None:
    assert parse_gold("C/D") == (Disposition.EMERGENCY, [Disposition.EMERGENCY, Disposition.URGENT])
    assert parse_gold("A")[0] == Disposition.SELF_CARE
