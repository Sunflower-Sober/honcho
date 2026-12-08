"""The API under a full DB pool: 503 with Retry-After, the pool sized from the API's
concurrency, and a hybrid recall that stops at its time budget."""

import time

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text
from sqlalchemy.exc import TimeoutError as PoolTimeoutError
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

from src import db as db_module
from src.config import settings
from src.crud import hybrid_context
from src.db import ReadSessionLocal, SessionLocal
from src.exceptions import SearchTimeoutError
from src.main import app
from src.models import Peer, Workspace


def test_pool_follows_api_concurrency(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings.DB, "API_CONCURRENCY", None)
    assert db_module.api_pool_size() == settings.DB.POOL_SIZE
    assert db_module.api_max_overflow() == settings.DB.MAX_OVERFLOW
    monkeypatch.setattr(settings.DB, "API_CONCURRENCY", 20)
    assert (db_module.api_pool_size(), db_module.api_max_overflow()) == (20, 20)


def test_pool_timeout_is_503_with_retry_after(
    client: TestClient,
    sample_data: tuple[Workspace, Peer],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace, peer = sample_data

    async def no_connection(*_args: object, **_kwargs: object) -> None:
        raise PoolTimeoutError(
            "QueuePool limit of size 10 overflow 20 reached, connection timed out, timeout 5.00"
        )

    monkeypatch.setattr("src.routers.peers.crud.get_peer_card", no_connection)
    response = client.get(f"/v3/workspaces/{workspace.name}/peers/{peer.name}/context")
    assert response.status_code == 503
    assert response.headers["Retry-After"] == "2"


@pytest.mark.asyncio
async def test_hybrid_recall_stops_at_its_budget(
    sample_data: tuple[Workspace, Peer],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace, peer = sample_data
    monkeypatch.setattr(settings.TEMPORAL, "CONTEXT_TIMEOUT_MS", 100)
    real_lexemes = hybrid_context._lexemes  # pyright: ignore[reportPrivateUsage]

    async def slow_lexemes(db, query, words):  # pyright: ignore
        await db.execute(text("SELECT pg_sleep(3)"))
        return await real_lexemes(db, query, words)

    monkeypatch.setattr(hybrid_context, "_lexemes", slow_lexemes)
    with pytest.raises(SearchTimeoutError):
        await hybrid_context.hybrid_peer_context(
            workspace.name,
            observer=peer.name,
            observed=peer.name,
            query="where does she work",
            embedding=None,
        )


@pytest.mark.asyncio
async def test_hybrid_budget_covers_every_statement(
    sample_data: tuple[Workspace, Peer],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Statements that each fit the budget but together exceed it: the recall still stops."""
    workspace, peer = sample_data
    monkeypatch.setattr(settings.TEMPORAL, "CONTEXT_TIMEOUT_MS", 400)
    real_candidates = hybrid_context._fact_candidates  # pyright: ignore[reportPrivateUsage]

    async def five_slow_statements(db, *args, **kwargs):  # pyright: ignore
        for _ in range(5):
            await db.execute(text("SELECT pg_sleep(0.2)"))
        return await real_candidates(db, *args, **kwargs)

    monkeypatch.setattr(hybrid_context, "_fact_candidates", five_slow_statements)
    started = time.monotonic()
    with pytest.raises(SearchTimeoutError):
        await hybrid_context.hybrid_peer_context(
            workspace.name,
            observer=peer.name,
            observed=peer.name,
            query="where does she work",
            embedding=None,
        )
    # stopped at the budget, not after the five statements (1 s)
    assert time.monotonic() - started < 0.7


@pytest.mark.asyncio
async def test_a_real_pool_timeout_is_503(
    db_engine: AsyncEngine,
    sample_data: tuple[Workspace, Peer],
) -> None:
    """A pool of one connection, held: the route's own checkout times out, and the app answers 503."""
    workspace, peer = sample_data
    small = create_async_engine(
        db_engine.url.render_as_string(hide_password=False),
        pool_size=1,
        max_overflow=0,
        pool_timeout=0.1,
    )
    binds = (SessionLocal.kw["bind"], ReadSessionLocal.kw["bind"])
    SessionLocal.configure(bind=small)
    ReadSessionLocal.configure(bind=small.execution_options(isolation_level="AUTOCOMMIT"))
    held = await small.connect()
    try:
        headers = {}
        if settings.AUTH.USE_AUTH:
            from src.security import create_admin_jwt

            headers["Authorization"] = f"Bearer {create_admin_jwt()}"
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as http:
            response = await http.get(
                f"/v3/workspaces/{workspace.name}/peers/{peer.name}/context",
                headers=headers,
            )
        assert response.status_code == 503
        assert response.headers["Retry-After"] == "2"
    finally:
        await held.close()
        SessionLocal.configure(bind=binds[0])
        ReadSessionLocal.configure(bind=binds[1])
        await small.dispose()


@pytest.mark.asyncio
async def test_hybrid_recall_when_messages_vanish_between_reads(
    sample_data: tuple[Workspace, Peer],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A ranked message that is gone by the content read (a hard delete): no crash."""
    workspace, peer = sample_data

    async def gone(*_args, **_kwargs):  # pyright: ignore
        return {"no-such-message": 1.0}

    monkeypatch.setattr(hybrid_context, "_message_candidates", gone)
    out = await hybrid_context.hybrid_peer_context(
        workspace.name,
        observer=peer.name,
        observed=peer.name,
        query="where does she work",
        embedding=None,
    )
    assert isinstance(out, str)


def test_an_unknown_recall_tuning_key_is_a_400_naming_it(
    client: TestClient, sample_data: tuple[Workspace, Peer]
) -> None:
    workspace, peer = sample_data
    response = client.post(f"/v3/workspaces/{workspace.name}/peers/{peer.name}/context",
                           json={"recall_tuning": {"plan_clok": True}})
    assert response.status_code == 400 and "plan_clok" in response.text


def test_a_recall_tuning_value_that_is_not_a_flag_is_ignored(
    client: TestClient, sample_data: tuple[Workspace, Peer]
) -> None:
    workspace, peer = sample_data
    response = client.post(f"/v3/workspaces/{workspace.name}/peers/{peer.name}/context",
                           json={"recall_tuning": {"plan_clock": "maybe"}})
    assert response.status_code == 200
