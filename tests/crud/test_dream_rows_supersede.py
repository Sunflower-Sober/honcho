# ruff: noqa: F401, F811 - pytest fixtures imported by name
"""Supersede reaches the dreamer's conclusions. A dream row (deductive, inductive) is a pending
row like any other, so it is judged and can be closed; and one built on an old fact the new fact
replaces joins the judge's candidates even when its wording is far from the new fact (it never
did: only the 4 nearest facts and their copies were candidates). All text is synthetic."""

import datetime as dt
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from src import models
from src.crud import temporal_facts as T
from tests.crud.test_temporal_lease import (
    add_fact,
    closed_by,
    llm,
    make_collection,
    no_attempt_pauses,
    prompts,
    set_said,
    unit,
)

NOW = dt.datetime.now(dt.UTC)


async def run_once(ws: str, o: str, u: str) -> T.TemporalResult:
    token = await T.take_lease(ws, o, u)
    assert token
    try:
        return await T.apply_temporal(ws, observer=o, observed=u, lease=token)
    finally:
        await T.release_lease(ws, o, u, token)


async def dream_row(
    db: AsyncSession,
    ws: str,
    content: str,
    emb: list[float],
    sources: list[str],
    level: str = "deductive",
) -> str:
    """A conclusion as the dreamer writes it: its level, its sources in document_sources."""
    row = await add_fact(db, ws, content, emb, processed=True)
    await db.execute(
        models.Document.__table__.update()
        .where(models.Document.id == row)
        .values(level=level)
    )
    for k, s in enumerate(sources):
        db.add(
            models.DocumentSource(
                derived_id=row, source_id=s, workspace_name=ws, position=k
            )
        )
    await db.flush()
    await set_said(db, row, NOW - dt.timedelta(days=20), processed=True)
    return row


def close_all(prompts: list[Any]):
    """A judge that closes every old fact it sees with the first new one."""

    def judge():
        judged, olds = prompts[-1]
        return T.SupersedeOutput(
            closes=[T.SupersedeChoice(new=1, old=list(range(1, len(olds) + 1)))]
        )

    return judge


async def test_a_pending_dream_row_is_judged_and_can_be_closed(
    db_session: AsyncSession, llm: dict[str, Any], prompts: list[Any]
):
    ws, o, u = await make_collection(db_session)
    job = await add_fact(
        db_session, ws, "u works at the bakery", unit(0), processed=True
    )
    await set_said(db_session, job, NOW - dt.timedelta(days=30), processed=True)
    pending_dream = await add_fact(
        db_session,
        ws,
        "u likely starts work early as a baker",
        unit(0, 0.2),
        processed=False,
    )
    await db_session.execute(
        models.Document.__table__.update()
        .where(models.Document.id == pending_dream)
        .values(level="deductive")
    )
    await set_said(
        db_session, pending_dream, NOW - dt.timedelta(days=29), processed=False
    )
    await run_once(ws, o, u)
    new = await add_fact(
        db_session,
        ws,
        "u quit the bakery and now works at the library",
        unit(0, 0.1),
        processed=False,
    )
    await set_said(db_session, new, NOW, processed=False)
    llm["behaviour"] = close_all(prompts)
    await run_once(ws, o, u)
    judged, olds = prompts[-1]
    assert pending_dream in {x.id for x in olds}
    assert await closed_by(db_session, pending_dream) == new


async def test_a_dream_row_built_on_the_replaced_fact_reaches_the_judge(
    db_session: AsyncSession, llm: dict[str, Any], prompts: list[Any]
):
    ws, o, u = await make_collection(db_session)
    job = await add_fact(
        db_session, ws, "u works at the bakery", unit(0), processed=True
    )
    await set_said(db_session, job, NOW - dt.timedelta(days=30), processed=True)
    far = await dream_row(
        db_session, ws, "u's early shifts shape their morning routine", unit(7), [job]
    )
    other = await dream_row(
        db_session, ws, "u enjoys long walks", unit(8), ["a" * 21], level="inductive"
    )
    new = await add_fact(
        db_session,
        ws,
        "u quit the bakery and now works at the library",
        unit(0, 0.1),
        processed=False,
    )
    await set_said(db_session, new, NOW, processed=False)
    llm["behaviour"] = close_all(prompts)
    await run_once(ws, o, u)
    judged, olds = prompts[-1]
    ids = {x.id for x in olds}
    assert {job, far} <= ids and other not in ids
    assert await closed_by(db_session, far) == new
    assert await closed_by(db_session, other) is None
