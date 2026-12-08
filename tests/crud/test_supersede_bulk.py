"""Supersede in a bulk ingest.

(a) The sweep runs as many collections at once as there are run slots. One after another, a
sweep used one slot whatever the cap, so the rows passes left pending (every slot taken)
waited for one collection at a time.
(b) A fact still waiting for supersede (recorded_at NULL) takes the time of the message it
cites in recall, not its ingest time, so it neither shows the ingest date nor sorts newest.
"""

import asyncio
import datetime as dt

import pytest
from nanoid import generate as generate_nanoid
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession

from src import models
from src.config import settings
from src.crud import hybrid_context as hc
from src.crud import temporal_facts as T
from src.dependencies import tracked_db
from tests.crud.test_temporal_lease import add_fact, make_collection, unit


@pytest.mark.asyncio
async def test_sweep_runs_collections_at_once_up_to_the_cap(
    db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(settings.TEMPORAL, "MAX_CONCURRENT_RUNS", 3)
    workspaces: list[str] = []
    for _ in range(6):
        ws, _o, _u = await make_collection(db_session)
        for i in range(5):
            await add_fact(db_session, ws, f"synthetic fact {i}", unit(i), processed=False, age_min=10)
        workspaces.append(ws)
    await db_session.commit()
    live = {"now": 0, "peak": 0}

    async def fake_run(workspace_name: str, *, observer: str, observed: str, lease: str) -> T.TemporalResult:
        live["now"] += 1
        live["peak"] = max(live["peak"], live["now"])
        try:
            await asyncio.sleep(0.3)
            async with tracked_db("test.fake_run") as db:
                n = len((await db.execute(text(
                    "UPDATE documents SET recorded_at = now() WHERE workspace_name = :w AND recorded_at IS NULL"
                    + " RETURNING id"), {"w": workspace_name})).all())
                await db.commit()
            return T.TemporalResult(processed=n)
        finally:
            live["now"] -= 1

    monkeypatch.setattr(T, "apply_temporal", fake_run)
    assert await T.sweep_pending() == 6
    assert live["peak"] == 3  # never more than the slots, and all of them used
    left = await db_session.scalar(
        select(text("count(*)")).select_from(models.Document).where(
            models.Document.workspace_name.in_(workspaces), models.Document.recorded_at.is_(None)))
    assert left == 0


@pytest.mark.asyncio
async def test_sweep_with_one_slot_runs_one_collection_at_a_time(
    db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(settings.TEMPORAL, "MAX_CONCURRENT_RUNS", 1)
    for _ in range(3):
        ws, _o, _u = await make_collection(db_session)
        await add_fact(db_session, ws, "synthetic fact", unit(1), processed=False, age_min=10)
    await db_session.commit()
    live = {"now": 0, "peak": 0}

    async def fake_run(workspace_name: str, *, observer: str, observed: str, lease: str) -> T.TemporalResult:
        live["now"] += 1
        live["peak"] = max(live["peak"], live["now"])
        try:
            await asyncio.sleep(0.1)
            async with tracked_db("test.fake_run") as db:
                await db.execute(text("UPDATE documents SET recorded_at = now() WHERE workspace_name = :w"),
                                 {"w": workspace_name})
                await db.commit()
            return T.TemporalResult(processed=1)
        finally:
            live["now"] -= 1

    monkeypatch.setattr(T, "apply_temporal", fake_run)
    await T.sweep_pending()
    assert live["peak"] == 1


async def _waiting_and_done_facts(db: AsyncSession) -> tuple[str, str, str, dt.datetime]:
    """A collection with one fact supersede has run on (said a day ago) and one still waiting
    that cites a message from 30 days ago but was ingested now. Returns (ws, done id, waiting
    id, the cited message's time)."""
    ws = str(generate_nanoid())
    db.add(models.Workspace(name=ws))
    await db.flush()
    db.add(models.Peer(name="u", workspace_name=ws))
    db.add(models.Session(name="chat", workspace_name=ws))
    await db.flush()
    db.add(models.Collection(workspace_name=ws, observer="u", observed="u"))
    now = dt.datetime.now(dt.UTC)
    said = now - dt.timedelta(days=30)
    msg = models.Message(workspace_name=ws, session_name="chat", peer_name="u", content="synthetic message",
                         seq_in_session=1, created_at=said)
    db.add(msg)
    await db.flush()
    done = models.Document(workspace_name=ws, observer="u", observed="u", session_name="chat",
                           content="synthetic done fact", level="explicit",
                           recorded_at=now - dt.timedelta(days=1), valid_from=now - dt.timedelta(days=1))
    waiting = models.Document(workspace_name=ws, observer="u", observed="u", session_name="chat",
                              content="synthetic waiting fact", level="explicit")
    db.add_all([done, waiting])
    await db.flush()
    db.add(models.ConclusionSourceMessage(conclusion_id=waiting.id, message_id=msg.public_id, workspace_name=ws))
    await db.commit()
    return ws, done.id, waiting.id, said


@pytest.mark.asyncio
async def test_waiting_fact_takes_its_message_time_and_does_not_sort_newest(db_session: AsyncSession):
    ws, done, waiting, said = await _waiting_and_done_facts(db_session)
    now = dt.datetime.now(dt.UTC)
    scores = await hc._fact_candidates(db_session, ws, "u", "u", "", None, now, [], {})
    # Only the recency list scores these two: the fact said a day ago ranks above the one said
    # 30 days ago, although the waiting one was ingested later.
    assert scores[done] > scores[waiting]
    D = models.Document
    got = await db_session.scalar(select(hc.fact_said_at(D)).where(D.id == waiting))
    assert got == said


@pytest.mark.asyncio
async def test_recall_renders_a_waiting_fact_with_its_message_date(db_session: AsyncSession):
    ws, _done, _waiting, said = await _waiting_and_done_facts(db_session)
    out = await hc.hybrid_peer_context(ws, observer="u", observed="u", query="synthetic waiting fact",
                                       embedding=None, skip_recent_messages=0)
    line = next(ln for ln in out.splitlines() if "synthetic waiting fact" in ln)
    assert line.startswith(f"- [{said:%Y-%m-%d},"), line  # e.g. "- [2026-11-06, today] ..."


async def _uncited_waiting_fact(db: AsyncSession, message_created_at: str | None) -> tuple[str, str]:
    """A collection with one fact still waiting for supersede that cites no message (a dream
    conclusion, or a deriver fact the model gave no source for), with the given
    ``message_created_at`` in its metadata. Returns (ws, fact id)."""
    ws = str(generate_nanoid())
    db.add(models.Workspace(name=ws))
    await db.flush()
    db.add(models.Peer(name="u", workspace_name=ws))
    db.add(models.Session(name="chat", workspace_name=ws))
    await db.flush()
    db.add(models.Collection(workspace_name=ws, observer="u", observed="u"))
    meta = {"message_created_at": message_created_at} if message_created_at is not None else {}
    fact = models.Document(workspace_name=ws, observer="u", observed="u", session_name="chat",
                           content="synthetic uncited waiting fact", level="explicit", internal_metadata=meta)
    db.add(fact)
    await db.commit()
    return ws, fact.id


@pytest.mark.asyncio
async def test_uncited_waiting_fact_takes_its_metadata_message_time(db_session: AsyncSession):
    """Before supersede runs, recall dates an uncited fact as supersede will (temporal_facts._said_at):
    by its metadata message time, not the ingest time, so an old fact ingested today is not "today"."""
    said = (dt.datetime.now(dt.UTC) - dt.timedelta(days=400)).replace(microsecond=0)
    ws, fid = await _uncited_waiting_fact(db_session, said.strftime("%Y-%m-%dT%H:%M:%SZ"))
    D = models.Document
    got = await db_session.scalar(select(hc.fact_said_at(D)).where(D.id == fid))
    assert got == said
    row = (await db_session.execute(select(D.internal_metadata, D.created_at).where(D.id == fid))).one()
    assert T._said_at(None, row[0]) == said  # the same time supersede will store
    out = await hc.hybrid_peer_context(ws, observer="u", observed="u", query="synthetic uncited waiting fact",
                                       embedding=None, skip_recent_messages=0)
    line = next(ln for ln in out.splitlines() if "synthetic uncited waiting fact" in ln)
    assert "today" not in line.split("]")[0], line


@pytest.mark.parametrize("raw", ["not a date", "2025-13", "", None])
@pytest.mark.asyncio
async def test_uncited_waiting_fact_with_no_usable_metadata_time_has_no_said_time(
    db_session: AsyncSession, raw: str | None
):
    """No real time: the said time is NULL (recall shows "date unknown"), never the ingest time.
    Supersede marks it processed and it stays unknown."""
    ws, fid = await _uncited_waiting_fact(db_session, raw)
    D = models.Document
    assert await db_session.scalar(select(hc.fact_said_at(D)).where(D.id == fid)) is None
    out = await hc.hybrid_peer_context(ws, observer="u", observed="u", query="synthetic uncited waiting fact",
                                       embedding=None, skip_recent_messages=0)
    line = next(ln for ln in out.splitlines() if "synthetic uncited waiting fact" in ln)
    assert line.startswith("- [date unknown]"), line
    await T.apply_temporal_backlog(ws, observer="u", observed="u")
    rec, said = (await db_session.execute(select(D.recorded_at, hc.fact_said_at(D)).where(D.id == fid))).one()
    await db_session.commit()
    assert rec is not None and said is None
