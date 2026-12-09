"""The dates the service accepts: years 1000 to 8999, UTC.

Python's datetime holds years 1 to 9999 and raises OverflowError ("date value out of range") when a
conversion or a day's arithmetic leaves that range: ``0001-01-01T00:00+05:00`` turned into UTC, or
the day before ``0001-01-01``. Postgres stores such a time and psycopg then fails to read the row
back. Either way the request was a 5xx.

So every date a client sends is checked at the API edge (``ApiDatetime``: a 422 that names
the field and the range), and every date a model writes or that is parsed from text is
dropped when it is outside the range (``bounded``). The range leaves centuries of margin, so
no window or offset arithmetic on an accepted date can overflow.
"""

from __future__ import annotations

import datetime as dt
from typing import Annotated, overload

from pydantic import AfterValidator

EARLIEST = dt.datetime(1000, 1, 1, tzinfo=dt.UTC)
LATEST = dt.datetime(9000, 1, 1, tzinfo=dt.UTC)  # exclusive
RANGE_TEXT = "between 1000-01-01 and 9000-01-01 (UTC)"


def in_range(t: dt.datetime | dt.date) -> bool:
    """Whether ``t`` is in the accepted range. A naive datetime is read as UTC."""
    if not isinstance(t, dt.datetime):
        return EARLIEST.date() <= t < LATEST.date()
    aware = t if t.tzinfo is not None else t.replace(tzinfo=dt.UTC)
    try:
        utc = aware.astimezone(dt.UTC)
    except OverflowError:
        return False
    return EARLIEST <= utc < LATEST


@overload
def bounded(t: dt.datetime | None) -> dt.datetime | None: ...
@overload
def bounded(t: dt.date | None) -> dt.date | None: ...
def bounded(t: dt.datetime | dt.date | None) -> dt.datetime | dt.date | None:
    """``t``, or None when it is outside the range. For model-made and parsed dates."""
    if t is None or not in_range(t):
        return None
    return t


def checked(t: dt.datetime) -> dt.datetime:
    """``t`` unchanged, or a ValueError (a 422 at the API) when it is outside the range."""
    if not in_range(t):
        raise ValueError(f"must be {RANGE_TEXT}")
    return t


# A datetime a client sends. Out of range is a 422 naming the field.
ApiDatetime = Annotated[dt.datetime, AfterValidator(checked)]
