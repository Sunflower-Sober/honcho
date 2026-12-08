"""The SQL of scripts/card_counts.py runs on this schema and reads what it says. Synthetic."""

import datetime as dt

from sqlalchemy import text, update
from sqlalchemy.ext.asyncio import AsyncSession

from scripts import card_counts as CC
from src import models
from tests.crud.test_temporal_lease import add_fact, make_collection, unit


async def test_the_scripts_queries_read_card_dream_and_facts(db_session: AsyncSession):
    ws, _, _ = await make_collection(db_session)
    await db_session.execute(
        update(models.Peer)
        .where(models.Peer.workspace_name == ws)
        .values(
            internal_metadata={"peer_card": ["ATTRIBUTE: Employer: Tansyfold Bakery"]}
        )
    )
    await db_session.execute(
        update(models.Collection)
        .where(models.Collection.workspace_name == ws)
        .values(
            internal_metadata={"dream": {"last_dream_at": "2026-12-01T00:00:00+00:00"}}
        )
    )
    old = await add_fact(
        db_session, ws, "u works at Tansyfold Bakery", unit(0), processed=True
    )
    await add_fact(db_session, ws, "u works at the library", unit(1), processed=True)
    await db_session.execute(
        update(models.Document)
        .where(models.Document.id == old)
        .values(valid_to=dt.datetime.now(dt.UTC))
    )
    await db_session.commit()
    rows = [
        r for r in (await db_session.execute(text(CC.PEERS_SQL))).all() if r[1] == ws
    ]
    assert len(rows) == 1
    tenant, _, peer, dreamed, card = rows[0]
    assert (peer, dreamed, card) == (
        "u",
        True,
        ["ATTRIBUTE: Employer: Tansyfold Bakery"],
    )
    facts = (
        await db_session.execute(
            text(
                CC.FACTS_SQL.replace("%s", ":p")
                .replace(":p", ":t", 1)
                .replace(":p", ":w", 1)
                .replace(":p", ":o", 1)
                .replace(":p", ":d", 1)
            ),
            {"t": tenant, "w": ws, "o": peer, "d": peer},
        )
    ).all()
    closed = [c for c, x in facts if x]
    current = [c for c, x in facts if not x]
    assert CC.counts(card, closed, current, peer) == (1, 1)
