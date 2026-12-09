"""a stored message time Postgres can't read never fails a recall.

``fact_said_at`` casts ``internal_metadata.message_created_at`` to a timestamp when it looks
like a full ISO timestamp. The regex alone let through values Postgres refuses ("date/time
field value out of range": 2024-02-31, hour 99, year 0000), so one such row made every
recall of its peer a 5xx. Now such a value is an unknown said time.
"""

from __future__ import annotations

import datetime as dt

import pytest
from nanoid import generate as generate_nanoid
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from src import models
from src.utils.said_time import fact_said_at

UNREADABLE = [
    "2024-02-31T00:00:00Z",
    "2024-13-01T00:00:00Z",
    "2024-01-01T99:00:00Z",
    "0000-01-01T00:00:00Z",
    "0001-01-01T00:00:00+05:00",
    "0999-12-31T00:00:00Z",
    "9999-12-31T23:00:00-05:00",
]


@pytest.mark.asyncio
@pytest.mark.parametrize("raw", UNREADABLE)
async def test_an_unreadable_metadata_time_is_an_unknown_said_time(
    db_session: AsyncSession, raw: str
) -> None:
    ws = str(generate_nanoid())
    db_session.add(models.Workspace(name=ws))
    await db_session.flush()
    db_session.add(models.Peer(name="u", workspace_name=ws))
    db_session.add(models.Session(name="chat", workspace_name=ws))
    await db_session.flush()
    db_session.add(models.Collection(workspace_name=ws, observer="u", observed="u"))
    await db_session.flush()
    good = models.Document(
        workspace_name=ws,
        observer="u",
        observed="u",
        session_name="chat",
        level="explicit",
        content="synthetic good",
        internal_metadata={"message_created_at": "2026-03-04T10:00:00Z"},
    )
    bad = models.Document(
        workspace_name=ws,
        observer="u",
        observed="u",
        session_name="chat",
        level="explicit",
        content="synthetic bad",
        internal_metadata={"message_created_at": raw},
    )
    db_session.add_all([good, bad])
    await db_session.flush()
    D = models.Document
    result = await db_session.execute(
        select(D.id, fact_said_at(D)).where(D.workspace_name == ws)
    )
    rows: dict[str, dt.datetime | None] = {rid: said for rid, said in result.tuples()}
    assert rows[bad.id] is None
    assert rows[good.id] == dt.datetime(2026, 3, 4, 10, tzinfo=dt.UTC)
