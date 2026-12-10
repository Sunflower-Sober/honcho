"""Graded inference levels per path (deriver, agreements, card, dream notes)."""

import datetime as dt

import pytest

from src.config import settings
from src.crud.hybrid_context import OFF, Item, _section, render
from src.deriver import verify as v
from src.deriver.prompts import agreements_section, minimal_deriver_prompt
from src.dreamer import specialists as sp
from src.utils.agent_tools import _split_card_cites

REF = dt.datetime(2026, 3, 20, tzinfo=dt.UTC)


def test_l3_is_the_minimal_prompt_unchanged() -> None:
    assert settings.DERIVER.INFERENCE_LEVEL == "L3"
    assert minimal_deriver_prompt("u", "<m/>") == minimal_deriver_prompt("u", "<m/>", level="L3")
    assert "NEVER WRITE MORE" not in minimal_deriver_prompt("u", "<m/>")


@pytest.mark.parametrize("level", ["L0", "L1", "L2"])
def test_graded_prompts(level: str) -> None:
    p = minimal_deriver_prompt("u7", "<m/>", level=level, earlier='<message idx="e1">x')
    assert "NEVER WRITE MORE THAN WAS SAID" in p
    assert "Write `u7` as the subject" in p
    # Earlier messages only where they may settle a referent.
    assert ("EARLIER MESSAGES" in p) == (level != "L0")
    assert ("said on 3 occasions" in p) == (level == "L2")
    assert ("never pick one of several people" in p) == (level != "L0")


def test_unknown_level_is_refused() -> None:
    with pytest.raises(ValueError):
        minimal_deriver_prompt("u", "<m/>", level="L9")


def test_agreements_level() -> None:
    assert "or by using it" in agreements_section("u", "L3")
    assert "or by using it" not in agreements_section("u", "L0")


def test_verify_level_rules(monkeypatch: pytest.MonkeyPatch) -> None:
    src = [v.Source("m0", True, "she called", None)]
    notes = [v.Note("u got a call", ["m0"])]
    assert "unsettled_referent" not in v.verify_prompt("u", "explicit", src, notes)
    monkeypatch.setattr(settings.DERIVER, "INFERENCE_LEVEL", "L1")
    assert "unsettled_referent" in v.verify_prompt("u", "explicit", src, notes)
    assert "unsettled_referent" not in v.verify_prompt("u", "agreement", src, notes)


def test_card_cites_are_split_off() -> None:
    lines, cites = _split_card_cites(["ATTRIBUTE: Works nights [id:abc] [id:d-2]", "IDENTITY: Name: Jo"])
    assert lines == ["ATTRIBUTE: Works nights", "IDENTITY: Name: Jo"]
    assert cites["attribute: works nights"] == ["abc", "d-2"]
    assert "identity: name: jo" not in cites or cites["identity: name: jo"] == []


def test_card_rules_by_level(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings.DREAM, "CARD_LEVEL", "L3")
    assert "Stated facts only" not in sp.peer_card_system_section(can_edit=True)
    monkeypatch.setattr(settings.DREAM, "CARD_LEVEL", "L1")
    assert "Stated facts only" in sp.peer_card_system_section(can_edit=True)
    assert "explicit observation" in sp.peer_card_system_section(can_edit=False)


def test_induction_counts_prompt(monkeypatch: pytest.MonkeyPatch) -> None:
    spec = sp.SPECIALISTS["induction"]
    monkeypatch.setattr(settings.DREAM, "INDUCTION_LEVEL", "L3")
    assert "psychologist" in spec.build_system_prompt("u")
    monkeypatch.setattr(settings.DREAM, "INDUCTION_LEVEL", "L2")
    p = spec.build_system_prompt("u")
    assert "said on <N> occasions" in p and "psychologist" not in p


def test_dream_notes_section() -> None:
    said = dt.datetime(2026, 3, 1, tzinfo=dt.UTC)
    stated = Item("fact", "a", "u works nights.", said, 1.0)
    noted = Item("fact", "b", "u said on 3 occasions that cravings came at 5pm.", said, 1.0, inferred=True)
    assert _section(stated, REF, OFF) == "current"
    assert _section(noted, REF, OFF) == "notes"
    out = render([stated, noted], REF, "u", OFF)
    assert out.index("Coach's notes, inferred") > out.index("u works nights.")
    assert out.index("cravings came at 5pm") > out.index("Coach's notes, inferred")


def test_verify_keeps_the_members_word_over_the_coachs() -> None:
    src = [v.Source("m0", True, "my partner Jo", None)]
    p = v.verify_prompt("u", "explicit", src, [v.Note("u's partner Jo knows", ["m0"])])
    assert "never the coach's (wife)" in p


def test_l2_recall_shows_only_counts_of_occasions(monkeypatch: pytest.MonkeyPatch) -> None:
    from sqlalchemy.dialects import postgresql

    from src.crud.hybrid_context import _fact_where

    def sql() -> str:
        return " ".join(
            str(w.compile(dialect=postgresql.dialect(), compile_kwargs={"literal_binds": True}))
            for w in _fact_where("w", "o", "p", REF)
        )

    monkeypatch.setattr(settings.TEMPORAL, "RECALL_LEVELS", ["explicit", "inductive"])
    monkeypatch.setattr(settings.DREAM, "INDUCTION_LEVEL", "L3")
    assert "occasions" not in sql()
    monkeypatch.setattr(settings.DREAM, "INDUCTION_LEVEL", "L2")
    assert "'occasions'" in sql()
    monkeypatch.setattr(settings.TEMPORAL, "RECALL_LEVELS", ["explicit"])
    assert "occasions" not in sql()


def test_production_defaults_are_the_chosen_levels() -> None:
    """Decision of 2026-12-09: card L1, dream output L2, deriver and agreements L3."""
    assert settings.DREAM.CARD_LEVEL == "L1"
    assert settings.DREAM.INDUCTION_LEVEL == "L2"
    assert "inductive" in settings.TEMPORAL.RECALL_LEVELS
    assert "deductive" not in settings.TEMPORAL.RECALL_LEVELS
    assert settings.DERIVER.INFERENCE_LEVEL == "L3"
    assert settings.DERIVER.AGREEMENTS_LEVEL == "L3"
    # Behaviour of the earlier branches stays off.
    assert settings.DERIVER.AGREEMENTS_ENABLED is False
    assert settings.DERIVER.SUBJECT_KEYS is False
    assert settings.TEMPORAL.RECALL_DREAM_NOTES is False
