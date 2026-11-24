from triage_gym.core.actions import Ask, Dispose, Invalid, parse_action
from triage_gym.core.cases import Disposition


def test_ask() -> None:
    assert parse_action("ASK: Does the pain spread anywhere?") == Ask("Does the pain spread anywhere?")


def test_dispose_with_advice() -> None:
    action = parse_action("DISPOSE: Emergency\nADVICE: Call 999 now.")
    assert action == Dispose(Disposition.EMERGENCY, "Call 999 now.")


def test_dispose_accepts_spaced_level() -> None:
    action = parse_action("DISPOSE: self care")
    assert isinstance(action, Dispose) and action.level is Disposition.SELF_CARE


def test_unknown_level_and_free_text_are_invalid() -> None:
    assert isinstance(parse_action("DISPOSE: maybe"), Invalid)
    assert isinstance(parse_action("I think you should see a doctor."), Invalid)


def test_dispose_wins_over_ask() -> None:
    assert isinstance(parse_action("ASK: anything else?\nDISPOSE: urgent"), Dispose)
