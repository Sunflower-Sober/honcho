"""The dreamer's read tools show only current facts: a fact supersede closed is history, and
a dream that read it as current deduced from it or put it back on the peer card. Other readers
(dialectic) still see every live row. Fails without the change. Synthetic text only."""

import asyncio
import datetime as dt

from sqlalchemy import update
from sqlalchemy.ext.asyncio import AsyncSession

from src import models
from src.crud import document as docs
from src.utils import agent_tools as A
from tests.crud.test_temporal_lease import add_fact, make_collection, unit


async def two_facts(db: AsyncSession) -> tuple[str, str, str]:
    ws, _, _ = await make_collection(db)
    old = await add_fact(db, ws, "u works at Tansyfold Bakery", unit(0), processed=True)
    new = await add_fact(db, ws, "u works at the library", unit(0, 0.1), processed=True)
    await db.execute(
        update(models.Document)
        .where(models.Document.id == old)
        .values(valid_to=dt.datetime.now(dt.UTC), superseded_by=new)
    )
    await db.commit()
    return ws, old, new


def ctx(ws: str, parent_category: str) -> A.ToolContext:
    return A.ToolContext(
        workspace_name=ws,
        observer="u",
        observed="u",
        session_name=None,
        current_messages=None,
        include_observation_ids=True,
        db_lock=asyncio.Lock(),
        parent_category=parent_category,
    )


async def test_get_recent_observations_hides_closed_facts_from_the_dreamer(
    db_session: AsyncSession,
):
    ws, _, _ = await two_facts(db_session)
    dream = await A._handle_get_recent_observations(ctx(ws, "dream"), {"limit": 10})  # pyright: ignore[reportPrivateUsage]
    other = await A._handle_get_recent_observations(ctx(ws, "dialectic"), {"limit": 10})  # pyright: ignore[reportPrivateUsage]
    assert "library" in dream and "Tansyfold" not in dream
    assert "library" in other and "Tansyfold" in other


async def test_vector_search_can_leave_out_closed_facts(db_session: AsyncSession):
    ws, old, new = await two_facts(db_session)
    q = unit(0, 0.05)
    current = await docs._query_documents_pgvector(
        db_session, ws, "u", "u", q, None, None, 10, True
    )  # pyright: ignore[reportPrivateUsage]
    every = await docs._query_documents_pgvector(
        db_session, ws, "u", "u", q, None, None, 10
    )  # pyright: ignore[reportPrivateUsage]
    assert [d.id for d in current] == [new]
    assert {d.id for d in every} == {old, new}
