"""The keep-events rule appears in the supersede prompt only when asked."""

import datetime as dt

from src.crud.temporal_facts import Old, Pending, supersede_prompt

T = dt.datetime(2026, 3, 1, tzinfo=dt.UTC)
NEW = [Pending("n", "Works at Brenvale Yard", T, T, None)]
OLD = [Old("o", "Drank at the Fenwick on 2026-02-01", T, T)]


def test_rule_only_with_keep_events():
    off = supersede_prompt("u", NEW, OLD)
    on = supersede_prompt("u", NEW, OLD, keep_events=True)
    assert "one-time event" not in off
    assert "one-time event" in on and "Only states, plans and preferences close" in on
    # the rule sits in the NOT-a-reason list, aligned with its other bullets
    lines = on.splitlines()
    i = next(k for k, x in enumerate(lines) if "one-time event" in x)
    assert lines[i].startswith("- ") and lines[i - 1].startswith("- you are unsure")
