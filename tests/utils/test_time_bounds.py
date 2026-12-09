"""no date a client, a model or a fact's text supplies can overflow.

Python's datetime raises OverflowError ("date value out of range") when a conversion to UTC
or a day's arithmetic leaves years 1-9999; the fuzz suite hit it as an intermittent 5xx on
ingest and representation. These tests pin the extreme inputs as explicit examples, so they
fail every time on the code before the fix, and fuzz the whole datetime range around them.
"""

from __future__ import annotations

import datetime as dt

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from src.utils import said_time, temporal
from src.utils.agent_tools import _parse_date  # pyright: ignore[reportPrivateUsage]
from src.utils.representation import (
    _safe_datetime_from_metadata,  # pyright: ignore[reportPrivateUsage]
)
from src.utils.time_bounds import EARLIEST, LATEST, bounded, checked, in_range

DERANDOMIZED = settings(
    derandomize=True, database=None, max_examples=300, deadline=None
)

offsets = st.integers(min_value=-(24 * 60 - 1), max_value=24 * 60 - 1).map(
    lambda m: dt.timezone(dt.timedelta(minutes=m))
)
any_datetime = st.datetimes(
    min_value=dt.datetime(1, 1, 1), max_value=dt.datetime(9999, 12, 31, 23, 59, 59)
)
aware = st.builds(lambda t, tz: t.replace(tzinfo=tz), any_datetime, offsets)

EXTREMES = [
    dt.datetime(1, 1, 1, tzinfo=dt.timezone(dt.timedelta(hours=5))),  # year 0 in UTC
    dt.datetime(9999, 12, 31, 23, tzinfo=dt.timezone(dt.timedelta(hours=-5))),  # 10000
    dt.datetime(1, 1, 1, tzinfo=dt.UTC),
    dt.datetime(9999, 12, 31, 23, 59, 59, tzinfo=dt.UTC),
    dt.datetime(999, 12, 31, 23, 59, 59, tzinfo=dt.UTC),
    dt.datetime(9000, 1, 1, tzinfo=dt.UTC),
]


@pytest.mark.parametrize("t", EXTREMES)
def test_an_extreme_time_is_out_of_range_and_a_422(t: dt.datetime) -> None:
    assert not in_range(t)
    assert bounded(t) is None
    with pytest.raises(ValueError, match="between 1000-01-01 and 9000-01-01"):
        checked(t)


def test_the_edges_of_the_range() -> None:
    assert in_range(EARLIEST)
    assert not in_range(LATEST)
    assert in_range(LATEST - dt.timedelta(microseconds=1))
    assert in_range(dt.datetime(2026, 12, 9))  # naive is read as UTC
    assert in_range(dt.date(1000, 1, 1)) and not in_range(dt.date(9000, 1, 1))


@DERANDOMIZED
@given(t=aware)
@example(t=EXTREMES[0])
@example(t=EXTREMES[1])
def test_in_range_is_total_and_an_accepted_time_survives_arithmetic(
    t: dt.datetime,
) -> None:
    """For every representable time and offset: no exception, and an accepted time can be
    turned into UTC, any zone, and moved by a year either way."""
    if not in_range(t):
        return
    utc = t.astimezone(dt.UTC)
    for tz in (
        dt.timezone(dt.timedelta(hours=14)),
        dt.timezone(dt.timedelta(hours=-14)),
    ):
        utc.astimezone(tz)
    _ = utc - dt.timedelta(days=366), utc + dt.timedelta(days=366)
    _ = utc.date() - dt.timedelta(days=366), utc.date() + dt.timedelta(days=366)


# --- model-made and stored dates: dropped, never raised -------------------------------


@pytest.mark.parametrize(
    "raw",
    [
        "0001-01-01T00:00:00+05:00",
        "9999-12-31T23:00:00-05:00",
        "0001-01-01T00:00:00Z",
        "0999-06-01T00:00:00Z",
        "9999-12-31T23:59:59Z",
    ],
)
def test_a_metadata_said_time_out_of_range_is_unknown(raw: str) -> None:
    assert said_time.metadata_said_at({"message_created_at": raw}) is None
    assert said_time.said_at(metadata={"message_created_at": raw}) is None


def test_a_metadata_said_time_in_range_is_kept() -> None:
    raw = "2026-03-04T10:00:00+02:00"
    assert said_time.metadata_said_at({"message_created_at": raw}) == dt.datetime(
        2026, 3, 4, 8, tzinfo=dt.UTC
    )


@pytest.mark.parametrize(
    "value",
    [
        "0001-01-01T00:00:00+05:00",
        "9999-12-31T23:00:00-05:00",
        "0001",
        "9999-12",
        "0500-01-01",
    ],
)
def test_a_model_written_validity_date_out_of_range_is_dropped(value: str) -> None:
    assert temporal.parse_when(value) is None


def test_a_model_written_validity_date_in_range_is_kept() -> None:
    assert temporal.parse_when("2026-03") == dt.datetime(2026, 3, 1, tzinfo=dt.UTC)


REF = dt.datetime(2026, 12, 9, 12, tzinfo=dt.UTC)


@pytest.mark.parametrize(
    "text",
    [
        "Sober for 9999 years now",
        "I quit 9999 years ago",
        "2026 years ago I started",
        "9999 months clean",
        "met on 0001-01-01 and again on January 1, 9999",
        "born 0999-12-31",
    ],
)
def test_a_fact_with_an_impossible_date_in_its_text_does_not_raise(text: str) -> None:
    """Recall rebuilds each fact's span from its text (hybrid_context._span); supersede
    anchors it at write time. Before the fix, "9999 years ago" raised ValueError there."""
    temporal.resolve(text, REF)
    temporal.anchor(text, REF)
    span = temporal.time_span(text, REF.date())
    for d in temporal.absolute_dates(text, REF):
        assert in_range(d)
    if span is not None:
        assert in_range(span.start) and in_range(span.end)


@DERANDOMIZED
@given(
    n=st.integers(min_value=0, max_value=9999),
    unit=st.sampled_from(
        ["day", "days", "week", "weeks", "month", "months", "year", "years"]
    ),
    form=st.sampled_from(["{n} {u} ago", "{n} {u} sober", "sober for {n} {u}"]),
    ref=st.dates(min_value=dt.date(1000, 1, 1), max_value=dt.date(8999, 12, 31)),
)
@example(n=9999, unit="years", form="{n} {u} ago", ref=dt.date(2026, 12, 9))
@example(n=9999, unit="days", form="{n} {u} sober", ref=dt.date(1000, 1, 2))
def test_any_relative_phrase_resolves_or_is_left_alone(
    n: int, unit: str, form: str, ref: dt.date
) -> None:
    text = form.format(n=n, u=unit)
    for r in temporal.resolve(text, ref):
        assert in_range(r.date)
    temporal.time_span(text, ref)


@pytest.mark.parametrize(
    "raw", ["0001-01-01T00:00:00+05:00", "9999-12-31T23:00:00-05:00"]
)
def test_an_agent_tool_date_out_of_range_is_a_tool_error(raw: str) -> None:
    result = _parse_date(raw, "after_date")
    assert isinstance(result, str) and "out of range" in result


def test_representation_metadata_time_out_of_range_falls_back() -> None:
    fallback = dt.datetime(2026, 1, 2, 3, 4, 5)
    got = _safe_datetime_from_metadata(
        {"message_created_at": "0001-01-01T00:00:00+05:00"}, fallback
    )
    assert got == fallback
