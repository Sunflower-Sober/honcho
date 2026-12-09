"""Hybrid recall reads the message side on a second connection while the fact side runs.

The two sides share no input, so they run together; TEMPORAL_CONTEXT_PARALLEL=false keeps one
connection.
"""

import asyncio
import datetime as dt
from contextlib import asynccontextmanager
from typing import Any

import pytest

from src.config import settings
from src.crud import hybrid_context as hc
from src.exceptions import SearchTimeoutError


class _Raw:
    def __init__(self, name: str, budget_ms: int | None) -> None:
        self.name, self.budget_ms, self.info = name, budget_ms, {}


def _patch(monkeypatch: pytest.MonkeyPatch, fact_error: Exception | None = None) -> dict[str, Any]:
    seen: dict[str, Any] = {"sessions": [], "cancelled": False}

    @asynccontextmanager
    async def search_db(name: str, *, budget_ms: int | None = None):
        raw = _Raw(name, budget_ms)
        seen["sessions"].append(raw)
        yield raw

    async def lexemes(_db: Any, _query: str, _words: list[str]):
        return [], {}

    async def facts(db: Any, *_a: Any):
        seen["facts"] = db._db.name
        await asyncio.sleep(0.01)
        if fact_error is not None:
            raise fact_error
        return {}, None

    async def cutoff(db: Any, *_a: Any):
        seen["cutoff"] = db._db.name
        return None

    async def messages(db: Any, *_a: Any):
        seen["messages"] = db._db.name
        try:
            await asyncio.sleep(0.05)
        except asyncio.CancelledError:
            seen["cancelled"] = True
            raise
        return {}, None

    monkeypatch.setattr(hc, "search_db", search_db)
    monkeypatch.setattr(hc, "search_time_left_ms", lambda _db: 1234)
    monkeypatch.setattr(hc, "_lexemes", lexemes)
    monkeypatch.setattr(hc, "_fact_side", facts)
    monkeypatch.setattr(hc, "_recent_cutoff", cutoff)
    monkeypatch.setattr(hc, "_message_scores", messages)
    return seen


async def _recall() -> str:
    return await hc.hybrid_peer_context(
        "ws1", observer="user", observed="user", query="hello there", embedding=None,
        reference_time=dt.datetime.now(dt.UTC),
    )


@pytest.mark.asyncio
async def test_message_side_runs_on_its_own_session_with_the_time_left(monkeypatch: pytest.MonkeyPatch):
    seen = _patch(monkeypatch)
    monkeypatch.setattr(settings.TEMPORAL, "CONTEXT_PARALLEL", True)
    assert await _recall() == ""
    assert seen["facts"] == "peers.context.hybrid"
    assert seen["cutoff"] == seen["messages"] == "peers.context.hybrid.messages"
    assert [s.budget_ms for s in seen["sessions"]] == [settings.TEMPORAL.CONTEXT_TIMEOUT_MS, 1234]


@pytest.mark.asyncio
async def test_switch_off_keeps_one_session(monkeypatch: pytest.MonkeyPatch):
    seen = _patch(monkeypatch)
    monkeypatch.setattr(settings.TEMPORAL, "CONTEXT_PARALLEL", False)
    assert await _recall() == ""
    assert len(seen["sessions"]) == 1
    assert seen["facts"] == seen["cutoff"] == seen["messages"] == "peers.context.hybrid"


@pytest.mark.asyncio
async def test_fact_side_error_stops_the_message_side(monkeypatch: pytest.MonkeyPatch):
    seen = _patch(monkeypatch, fact_error=SearchTimeoutError())
    monkeypatch.setattr(settings.TEMPORAL, "CONTEXT_PARALLEL", True)
    with pytest.raises(SearchTimeoutError):
        await _recall()
    assert seen["cancelled"]


@pytest.mark.asyncio
async def test_message_side_with_no_time_left_is_a_timeout():
    with pytest.raises(SearchTimeoutError):
        await hc._message_side(0, "ws1", "user", None, dt.datetime.now(dt.UTC), 15, [], {})


@pytest.mark.asyncio
async def test_second_connections_are_capped_and_given_back(monkeypatch: pytest.MonkeyPatch):
    """3 recalls at once with a cap of 2: two read the message side on a second session, the
    third reads both sides on its own. Every second connection is given back, also after an error."""
    seen = _patch(monkeypatch)
    monkeypatch.setattr(settings.TEMPORAL, "CONTEXT_PARALLEL", True)
    monkeypatch.setattr(hc, "_second_connection_cap", lambda: 2)
    assert hc._second_connections == 0
    assert await asyncio.gather(_recall(), _recall(), _recall()) == ["", "", ""]
    names = [s.name for s in seen["sessions"]]
    assert names.count("peers.context.hybrid") == 3
    assert names.count("peers.context.hybrid.messages") == 2
    assert hc._second_connections == 0

    _patch(monkeypatch, fact_error=SearchTimeoutError())
    with pytest.raises(SearchTimeoutError):
        await _recall()
    assert hc._second_connections == 0


def test_the_cap_is_a_quarter_of_the_pool(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(settings.DB, "POOL_CLASS", "default")
    monkeypatch.setattr(hc, "api_pool_size", lambda: 10)
    monkeypatch.setattr(hc, "api_max_overflow", lambda: 20)
    assert hc._second_connection_cap() == 7
    monkeypatch.setattr(settings.DB, "POOL_CLASS", "null")
    assert hc._second_connection_cap() > 1000
