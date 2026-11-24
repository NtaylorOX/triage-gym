from triage_gym.core.cases import Case
from triage_gym.core.matcher import apply_persona_rules, needs_specific_ask, parse_revealed
from triage_gym.core.personas import get_persona


def test_parse_revealed() -> None:
    assert parse_revealed('Sure: {"revealed": ["a", "b"]}') == ["a", "b"]
    assert parse_revealed("not json") == []
    assert parse_revealed('{"revealed": [1, "a"]}') == ["a"]


def test_rules_drop_unknown_and_cap(chest_pain: Case) -> None:
    plain = get_persona("plain")
    ids = ["nope", "radiation", "sweating", "smoker"]
    assert apply_persona_rules(ids, chest_pain, plain, chest_pain.hidden) == ["radiation", "sweating"]


def test_proxy_cannot_reveal_unobservable(chest_pain: Case) -> None:
    proxy = get_persona("proxy")
    revealed = apply_persona_rules(["radiation", "sweating"], chest_pain, proxy, chest_pain.hidden)
    assert revealed == ["sweating"]


def test_terse_reveals_one(chest_pain: Case) -> None:
    terse = get_persona("terse")
    revealed = apply_persona_rules(["radiation", "sweating"], chest_pain, terse, chest_pain.hidden)
    assert revealed == ["radiation"]


def test_minimiser_makes_red_flags_specific(chest_pain: Case) -> None:
    sweating = chest_pain.fact("sweating")
    assert not needs_specific_ask(sweating, get_persona("plain"))
    assert needs_specific_ask(sweating, get_persona("minimiser"))
