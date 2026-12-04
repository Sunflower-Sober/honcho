"""Relative dates resolve against the message's own time (src/utils/temporal.py)."""

import datetime as dt

from src.utils.temporal import anchor, asks_about_past, parse_when, resolve

# A Wednesday.
REF = dt.datetime(2026, 3, 4, 14, 0, tzinfo=dt.UTC)


def dates(text: str) -> list[tuple[str, dt.date, str]]:
    return [(r.phrase.lower(), r.date, r.kind) for r in resolve(text, REF)]


def test_last_weekday_is_the_previous_one():
    assert dates("I relapsed last Tuesday") == [("last tuesday", dt.date(2026, 3, 3), "point")]
    # Same weekday as the reference: a week back, not today.
    assert dates("since last Wednesday")[0][1] == dt.date(2026, 2, 25)


def test_next_and_this_weekday():
    assert dates("interview next Monday")[0][1] == dt.date(2026, 3, 9)
    assert dates("party this Friday")[0][1] == dt.date(2026, 3, 6)


def test_weeks_sober_is_a_start_date():
    assert dates("u-1 is 3 weeks sober") == [("3 weeks sober", dt.date(2026, 2, 11), "since")]
    assert dates("sober for two months")[0][1:] == (dt.date(2026, 1, 4), "since")
    assert dates("90 days clean")[0][1] == dt.date(2025, 12, 4)


def test_ago_yesterday_today():
    assert dates("a couple of days ago")[0][1] == dt.date(2026, 3, 2)
    assert dates("yesterday")[0][1] == dt.date(2026, 3, 3)
    assert dates("last night I drank")[0][1] == dt.date(2026, 3, 3)
    assert dates("tonight")[0][1] == dt.date(2026, 3, 4)


def test_month_arithmetic_clamps_the_day():
    ref = dt.date(2026, 3, 31)
    assert resolve("a month ago", ref)[0].date == dt.date(2026, 2, 28)


def test_anchor_appends_the_date_once_and_returns_the_start():
    text, start = anchor("u-1 is 3 weeks sober", REF)
    assert text == "u-1 is 3 weeks sober (since 2026-02-11)"
    assert start == dt.date(2026, 2, 11)
    again, _ = anchor(text, REF)
    assert again == text  # already anchored: unchanged


def test_anchor_leaves_absolute_text_alone():
    assert anchor("u-1 started a job at the bakery on 2026-03-01", REF) == (
        "u-1 started a job at the bakery on 2026-03-01",
        None,
    )


def test_history_cue():
    assert asks_about_past("how long have I been sober?")
    assert asks_about_past("what did I say about my sponsor before?")
    assert not asks_about_past("I feel rough today")


def test_parse_when():
    assert parse_when("2026-03") == dt.datetime(2026, 3, 1, tzinfo=dt.UTC)
    assert parse_when("not a date") is None
