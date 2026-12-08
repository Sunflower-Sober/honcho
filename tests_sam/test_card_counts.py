"""scripts/card_counts.py keeps the same match rule as src/crud/card_staleness.py."""

from scripts import card_counts as CC
from src.crud import card_staleness as CS

CARD = [
    "IDENTITY: Name: Dana",
    "ATTRIBUTE: Employer: Tansyfold Bakery",
    "ATTRIBUTE: Location: Leeds",
    "RELATIONSHIP: Sponsor: Marla",
    "ATTRIBUTE: Has 2 children",
]
FACTS = [
    "u works at Tansyfold Bakery",
    "u likes tea",
    "u's name is Dana",
    "u moved to Leeds in 2024",
    "u has 2 children",
    "u's sponsor is Marla",
    "u works at the library",
    "u goes to meetings",
]


def test_the_rule_is_the_same():
    assert CC._STOP == CS._STOP  # pyright: ignore[reportPrivateUsage]
    for fact in FACTS:
        assert CC.card_entries_stating(fact, CARD, "u") == CS.card_entries_stating(
            fact, CARD, "u"
        )


def test_counts_stale_entries_only_when_no_current_fact_states_them():
    closed = ["u works at Tansyfold Bakery", "u's name is Dana"]
    current = ["u works at the library", "u's name is Dana"]
    assert CC.counts(CARD, closed, current, "u") == (2, 1)
