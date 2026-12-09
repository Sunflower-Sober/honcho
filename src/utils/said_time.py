"""When the member said something: the one rule.

Every place that writes or reads the time a member said a fact for Sam goes through this module:
recall (fact_said_at in SQL), supersede (said_at, then recorded_at), dream conclusions (fact_said_at
of their premises) and the dream brief (said_at). Not changed: upstream's Representation (dialectic,
chat evidence, the dream agent's search tools), whose public evidence API needs a timestamp; it
still falls back to created_at for a row with no message_created_at. A message's own time is its
``created_at``, which the client sends; that is the only ``created_at`` that means "said".

A fact's said time, first that exists:
1. ``recorded_at``, once supersede has run (it wrote the time found by 2 and 3);
2. the newest message the fact cites;
3. ``internal_metadata.message_created_at`` (the deriver batch's message time; for a dream
   conclusion, its premises' said time), when it is a full ISO timestamp.
None of them: the said time is unknown (NULL), and recall shows "date unknown".

Never the fact's own ``created_at`` (its ingest time) and never now().

``recorded_at`` is also supersede's "processed" marker (NULL = pending). A fact with no said
time is still marked processed: supersede writes its ingest time there as a sort key only and
sets ``SAID_UNKNOWN_KEY`` in its metadata, which makes the said time NULL here.
"""

from __future__ import annotations

import datetime as dt
import re
from typing import Any

from sqlalchemy import DateTime, case, cast, func, select

from src import models
from src.utils.time_bounds import bounded

SAID_UNKNOWN_KEY = "said_at_unknown"
UNKNOWN_LABEL = "date unknown"

# The form format_datetime_utc writes (and other full ISO timestamps with a zone), years
# 1000 to 8999 (src/utils/time_bounds.py): an older or later year is not a said time.
ISO_TIMESTAMP_RE = r"^[1-8]\d{3}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(\.\d+)?(Z|[+-]\d{2}(:?\d{2})?)$"
_ISO = re.compile(ISO_TIMESTAMP_RE)


def _aware(t: dt.datetime) -> dt.datetime:
    return t if t.tzinfo else t.replace(tzinfo=dt.UTC)


def metadata_said_at(metadata: dict[str, Any] | None) -> dt.datetime | None:
    """Rule 3: ``message_created_at`` when it is a full ISO timestamp (as the SQL form reads it)."""
    raw = (metadata or {}).get("message_created_at")
    if isinstance(raw, dt.datetime):
        return bounded(_aware(raw))
    if not isinstance(raw, str) or not _ISO.match(raw.strip()):
        return None
    try:
        return bounded(_aware(dt.datetime.fromisoformat(raw.strip().replace("Z", "+00:00"))))
    except ValueError:
        return None


def said_at(
    *,
    recorded_at: dt.datetime | None = None,
    cited: dt.datetime | None = None,
    metadata: dict[str, Any] | None = None,
) -> dt.datetime | None:
    """The rule in Python: recorded_at, else the newest cited message, else the metadata
    message time, else None. Same order and same parse as ``fact_said_at``."""
    if (metadata or {}).get(SAID_UNKNOWN_KEY):
        return None
    for t in (recorded_at, cited):
        if t is not None:
            return _aware(t)
    return metadata_said_at(metadata)


def cited_said_at(D: Any = models.Document) -> Any:
    """SQL: the newest message the fact cites (NULL when it cites none)."""
    C, M = models.ConclusionSourceMessage, models.Message
    return (
        select(func.max(M.created_at))
        .select_from(C)
        .join(M, (M.tenant_id == C.tenant_id) & (M.public_id == C.message_id))
        .where(C.tenant_id == D.tenant_id, C.conclusion_id == D.id)
        .correlate(D)
        .scalar_subquery()
    )


def fact_said_at(D: Any = models.Document) -> Any:
    """SQL: the rule (module docstring). NULL when the said time is unknown. Order by it with
    ``.desc().nulls_last()``: Postgres puts NULLs first in a descending order."""
    raw = D.internal_metadata["message_created_at"].astext
    # Only a full ISO timestamp that Postgres can read is cast, so a malformed value (or one
    # the regex lets through, such as 2024-02-31 or hour 99) never fails the recall.
    castable = raw.op("~")(ISO_TIMESTAMP_RE) & func.pg_input_is_valid(raw, "timestamptz")
    meta = case((castable, cast(raw, DateTime(timezone=True))), else_=None)
    known = func.coalesce(D.recorded_at, cited_said_at(D), meta)
    return case((D.internal_metadata.has_key(SAID_UNKNOWN_KEY), None), else_=known)


def label_day(t: dt.datetime | None, ref: dt.datetime) -> str:
    """The calendar day of ``t`` in ``ref``'s zone, or "date unknown"."""
    if t is None:
        return UNKNOWN_LABEL
    return t.astimezone(ref.tzinfo).date().isoformat()
