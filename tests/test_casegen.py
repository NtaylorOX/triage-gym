from triage_gym.core.cases import Disposition
from triage_gym.data.casegen import COMPLAINTS, parse_case

GOOD = """```yaml
id: x
source: llm
patient: {age: 40, sex: female}
opening: "I feel awful"
disposition: urgent
acceptable: [urgent]
facts:
  - {id: a, text: t, kind: supportive, reveal: volunteered}
  - {id: b, text: t, kind: red_flag, reveal: on_ask, unlocked_by: q}
  - {id: c, text: t, kind: red_flag, reveal: on_ask, unlocked_by: q}
  - {id: d, text: t, kind: history, reveal: on_ask, unlocked_by: q}
```"""


def test_parse_accepts_good_and_overrides_id() -> None:
    case, why = parse_case(GOOD, "train-1", Disposition.URGENT)
    assert why is None and case is not None
    assert case.id == "train-1" and case.source == "synthetic"


def test_parse_rejects_wrong_level_and_garbage() -> None:
    assert parse_case(GOOD, "t", Disposition.EMERGENCY)[1] is not None
    assert parse_case("not: [valid", "t", Disposition.URGENT)[0] is None


def test_complaints_cover_all_levels() -> None:
    assert {d for _, d in COMPLAINTS} == set(Disposition)
