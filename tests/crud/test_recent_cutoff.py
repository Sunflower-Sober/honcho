"""Recall's recent-window cutoff reads only the peer's sessions.

The cutoff is the time of the ``skip``-th newest message in the peer's sessions. Ordered over the
workspace, Postgres walked the global ix_messages_created_at index and filtered by workspace
afterwards, so a workspace with fewer messages than the window read every message in the table.
These tests check the value and the plan.
"""

import datetime as dt
import json
from typing import Any, cast

import pytest
from nanoid import generate as generate_nanoid
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from src import models
from src.crud import hybrid_context as hc

T0 = dt.datetime(2026, 1, 1, tzinfo=dt.UTC)


class _Recording:
    """Passes scalar() through and keeps the statement, so the test can EXPLAIN it."""

    def __init__(self, db: AsyncSession) -> None:
        self.db = db
        self.statements: list[Any] = []

    async def scalar(self, stmt: Any, *a: Any, **k: Any) -> Any:
        self.statements.append(stmt)
        return await self.db.scalar(stmt, *a, **k)


async def _workspace(db: AsyncSession, peers: list[str], sessions: list[str]) -> str:
    ws = str(generate_nanoid())
    db.add(models.Workspace(name=ws))
    await db.flush()
    for p in peers:
        db.add(models.Peer(name=p, workspace_name=ws))
    for s in sessions:
        db.add(models.Session(name=s, workspace_name=ws))
    await db.flush()
    return ws


def _msg(
    ws: str, session: str, peer: str, seq: int, at: dt.datetime, **kw: Any
) -> models.Message:
    return models.Message(
        workspace_name=ws,
        session_name=session,
        peer_name=peer,
        content=f"synthetic {seq}",
        seq_in_session=seq,
        created_at=at,
        **kw,
    )


@pytest.mark.asyncio
async def test_cutoff_counts_every_author_in_the_peers_sessions_only(
    db_session: AsyncSession,
):
    ws = await _workspace(db_session, ["user", "sam", "other"], ["a", "b", "c"])
    other_ws = await _workspace(db_session, ["user"], ["a"])
    rows = [
        # session a: user and sam take turns, minutes 0..9
        *[
            _msg(
                ws,
                "a",
                "user" if i % 2 == 0 else "sam",
                i,
                T0 + dt.timedelta(minutes=i),
            )
            for i in range(10)
        ],
        # session b: user once at minute 20, sam at 21
        _msg(ws, "b", "user", 0, T0 + dt.timedelta(minutes=20)),
        _msg(ws, "b", "sam", 1, T0 + dt.timedelta(minutes=21)),
        # session c: the user never speaks there, so it does not count
        _msg(ws, "c", "other", 0, T0 + dt.timedelta(minutes=30)),
        # a deleted message and one after ref do not count
        _msg(ws, "a", "user", 10, T0 + dt.timedelta(minutes=19), deleted_at=T0),
        _msg(ws, "a", "user", 11, T0 + dt.timedelta(minutes=50)),
        # another workspace with the same names does not count
        _msg(other_ws, "a", "user", 0, T0 + dt.timedelta(minutes=15)),
    ]
    db_session.add_all(rows)
    await db_session.flush()
    ref = T0 + dt.timedelta(minutes=40)

    # newest first: 21 (b), 20 (b), 9, 8, 7 ... (a)
    assert await hc._recent_cutoff(db_session, ws, "user", ref, 1) == T0 + dt.timedelta(
        minutes=21
    )
    assert await hc._recent_cutoff(db_session, ws, "user", ref, 3) == T0 + dt.timedelta(
        minutes=9
    )
    assert await hc._recent_cutoff(db_session, ws, "user", ref, 12) == T0
    assert await hc._recent_cutoff(db_session, ws, "user", ref, 13) is None
    assert await hc._recent_cutoff(db_session, ws, "user", ref, 0) is None
    assert await hc._recent_cutoff(db_session, ws, "nobody", ref, 1) is None


def _nodes(plan: dict[str, Any]) -> list[dict[str, Any]]:
    out = [plan]
    for child in plan.get("Plans", []):
        out.extend(_nodes(child))
    return out


@pytest.mark.asyncio
async def test_small_workspace_cutoff_does_not_scan_other_workspaces(
    db_session: AsyncSession,
):
    """60k messages in 200 other workspaces and 5 in the probe's: the cutoff for the probe (window
    15) must read the probe's rows, not filter the whole table."""
    big = 200
    names = [str(generate_nanoid()) for _ in range(big)]
    await db_session.execute(
        text(
            "INSERT INTO workspaces (id, name) SELECT substr(md5(n), 1, 21), n FROM unnest(CAST(:n AS text[])) n"
        ),
        {"n": names},
    )
    await db_session.execute(
        text(
            "INSERT INTO peers (id, name, workspace_name) SELECT substr(md5(n || p), 1, 21), p, n"
            + " FROM unnest(CAST(:n AS text[])) n, unnest(ARRAY['user', 'sam']) p"
        ),
        {"n": names},
    )
    await db_session.execute(
        text(
            "INSERT INTO sessions (id, name, workspace_name) SELECT substr(md5(n || 's'), 1, 21), 'chat', n"
            + " FROM unnest(CAST(:n AS text[])) n"
        ),
        {"n": names},
    )
    await db_session.execute(
        text(
            "INSERT INTO messages (public_id, content, peer_name, workspace_name, session_name,"
            + " seq_in_session, created_at)"
            + " SELECT substr(md5(g::text), 1, 21), 'synthetic ' || g,"
            + " CASE WHEN g % 2 = 0 THEN 'user' ELSE 'sam' END,"
            + " (CAST(:n AS text[]))[1 + g % :big], 'chat', g,"
            + " CAST(:t0 AS timestamptz) + g * interval '1 minute'"
            + " FROM generate_series(1, 60000) g"
        ),
        {"n": names, "big": big, "t0": T0},
    )
    probe = await _workspace(db_session, ["user", "sam"], ["chat"])
    late = T0 + dt.timedelta(days=200)
    db_session.add_all(
        [
            _msg(
                probe,
                "chat",
                "user" if i % 2 == 0 else "sam",
                i,
                late + dt.timedelta(seconds=i),
            )
            for i in range(5)
        ]
    )
    await db_session.commit()
    await db_session.execute(text("ANALYZE messages"))
    await db_session.execute(text("ANALYZE sessions"))

    recording = _Recording(db_session)
    rec = cast(AsyncSession, cast(object, recording))
    ref = late + dt.timedelta(minutes=1)
    assert await hc._recent_cutoff(rec, probe, "user", ref, 15) is None
    assert (
        await hc._recent_cutoff(rec, names[4], "user", T0 + dt.timedelta(days=100), 15)
        is not None
    )

    conn = await db_session.connection()
    for stmt in recording.statements:
        compiled = stmt.compile(dialect=conn.dialect)
        result = await conn.exec_driver_sql(
            "EXPLAIN (ANALYZE, FORMAT JSON) " + str(compiled), compiled.params
        )
        raw = result.scalar_one()
        plan = (raw if isinstance(raw, list) else json.loads(raw))[0]["Plan"]
        nodes = _nodes(plan)
        assert not [
            n for n in nodes if n.get("Index Name") == "ix_messages_created_at"
        ], plan
        removed = sum(int(n.get("Rows Removed by Filter", 0)) for n in nodes)
        assert removed < 1000, (removed, plan)
