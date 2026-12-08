"""The no-query overview on a real Postgres: the SQL runs, a superseded fact is shown only as no
longer current, a deleted fact or message never shows, the budget holds, and the route serves it for
a POST /context with no search_query. Synthetic data only."""

import datetime as dt

import pytest
from fastapi.testclient import TestClient
from nanoid import generate as generate_nanoid
from sqlalchemy.ext.asyncio import AsyncSession

from src import models
from src.config import settings
from src.crud import hybrid_context as hc

NOW = dt.datetime.now(dt.UTC)


async def _store(db: AsyncSession) -> str:
    ws = str(generate_nanoid())
    db.add(models.Workspace(name=ws))
    await db.flush()
    db.add(models.Peer(name="u", workspace_name=ws))
    db.add(models.Session(name="chat", workspace_name=ws))
    await db.flush()
    db.add(models.Collection(workspace_name=ws, observer="u", observed="u"))

    def msg(seq: int, content: str, days_ago: int) -> models.Message:
        return models.Message(workspace_name=ws, session_name="chat", peer_name="u",
                              content=content, seq_in_session=seq,
                              created_at=NOW - dt.timedelta(days=days_ago))

    db.add_all([msg(1, "synthetic old message about tea", 40), msg(2, "synthetic newest message about walks", 1)])
    gone = msg(3, "synthetic deleted message", 2)
    gone.deleted_at = NOW
    db.add(gone)

    def fact(content: str, days_ago: int, derived: int = 1, **kw: object) -> models.Document:
        at = NOW - dt.timedelta(days=days_ago)
        return models.Document(workspace_name=ws, observer="u", observed="u", session_name="chat",
                               content=content, level="explicit", times_derived=derived,
                               recorded_at=at, valid_from=at, **kw)

    current = fact("synthetic user walks the dog daily", 3, derived=4)
    db.add(current)
    await db.flush()
    db.add(fact("synthetic user never walks", 30, derived=3,
                valid_to=NOW - dt.timedelta(days=3), superseded_by=current.id))
    db.add(fact("synthetic user likes green tea", 10))
    db.add(fact("synthetic deleted fact", 5, deleted_at=NOW))
    db.add_all(fact(f"synthetic filler fact number {i}", 20 + i) for i in range(30))
    await db.commit()
    return ws


@pytest.mark.asyncio
async def test_the_overview_runs_on_postgres_and_marks_old_facts(db_session: AsyncSession):
    ws = await _store(db_session)
    out = await hc.overview_peer_context(ws, observer="u", observed="u", reference_time=NOW,
                                         max_tokens=600)
    assert "synthetic user walks the dog daily" in out
    latest, _, rest = out.partition("Earlier facts")
    assert "synthetic user never walks" not in latest
    assert "synthetic user never walks" in rest
    assert "synthetic newest message about walks" in out
    assert "deleted" not in out
    assert hc.approx_tokens(out) <= 600


@pytest.mark.asyncio
async def test_the_overview_keeps_to_a_small_budget(db_session: AsyncSession):
    ws = await _store(db_session)
    out = await hc.overview_peer_context(ws, observer="u", observed="u", reference_time=NOW,
                                         max_tokens=80)
    assert 0 < hc.approx_tokens(out) <= 80


@pytest.mark.asyncio
async def test_post_context_without_a_query_serves_the_overview(
    client: TestClient, db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(settings.TEMPORAL, "DEFAULT_RETRIEVAL", "hybrid")
    ws = await _store(db_session)
    r = client.post(f"/v3/workspaces/{ws}/peers/u/context",
                    json={"max_conclusions": 20, "reference_time": NOW.isoformat(), "max_tokens": 600})
    assert r.status_code == 200, r.text
    rep = r.json()["representation"]
    assert rep.startswith(hc.LATEST_HEADING) or "Latest known facts" in rep
    latest, _, _ = rep.partition("Earlier facts")
    assert "synthetic user never walks" not in latest
