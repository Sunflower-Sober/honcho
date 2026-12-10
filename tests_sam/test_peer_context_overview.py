"""Hybrid peer context with no search query: an overview.

Without a query the hybrid path used to fall back to upstream's working representation,
which showed superseded facts as if current and ignored max_tokens and reference_time. Now it
ranks the live facts by most derived and most recent, adds the peer's newest messages, and
renders them like a recall. A fake store answers the SQL by table and order, so these tests
check the ranking, the filters the statements carry, and the rendering; not Postgres itself.
"""

import datetime as dt
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any

import pytest
from sqlalchemy.dialects import postgresql

from src.config import settings
from src.crud import hybrid_context as hc
from src.crud.hybrid_context import approx_tokens
from src.routers import peers

REF = dt.datetime(2026, 12, 1, 12, tzinfo=dt.UTC)


def day(d: int, m: int = 11) -> dt.datetime:
    return dt.datetime(2026, m, d, 9, tzinfo=dt.UTC)


@dataclass
class Fact:
    id: str
    content: str
    said: dt.datetime
    derived: int = 1
    valid_to: dt.datetime | None = None
    superseded_by: str | None = None


@dataclass
class Msg:
    id: str
    content: str
    at: dt.datetime


class _Rows:
    def __init__(self, rows: list[tuple[Any, ...]]) -> None:
        self._rows = rows

    def all(self) -> list[tuple[Any, ...]]:
        return self._rows


class FakeStore:
    """Answers the overview's statements from lists, as Postgres would for one peer pair.
    Only the facts and messages at or before the statement's time bound are candidates; the
    bound is read from the compiled SQL, so a statement without it fails the test."""

    def __init__(self, facts: list[Fact], messages: list[Msg]) -> None:
        self.facts, self.messages = facts, messages
        self.sql: list[str] = []
        self.info: dict[Any, Any] = {}

    async def execute(self, stmt: Any, *_a: Any, **_k: Any) -> _Rows:
        sql = str(stmt.compile(dialect=postgresql.dialect(), compile_kwargs={"literal_binds": True}))
        self.sql.append(sql)
        head = sql.split("FROM", 1)[0]
        if "messages.content" in head:
            # The rows and, in the same statement, the facts that cite each (none here).
            return _Rows([(m.id, m.content, m.at, None) for m in self.messages if f"'{m.id}'" in sql])
        if "documents.content" in head:
            return _Rows([(f.id, f.content, f.said, f.valid_to, f.superseded_by, None, None, "explicit")
                          for f in self.facts if f"'{f.id}'" in sql])
        if "documents.times_derived DESC" in sql:
            assert "documents.recorded_at <=" in sql and "documents.deleted_at IS NULL" in sql
            assert "documents.times_derived > 1" in sql
            live = [f for f in self.facts if f.said <= REF_BOUND[0] and f.derived > 1]
            return _Rows([(f.id,) for f in sorted(live, key=lambda f: (-f.derived, -f.said.timestamp()))])
        if "FROM public.documents" in head + sql.split("WHERE", 1)[0]:
            assert "documents.recorded_at <=" in sql
            live = [f for f in self.facts if f.said <= REF_BOUND[0]]
            return _Rows([(f.id,) for f in sorted(live, key=lambda f: -f.said.timestamp())])
        if "FROM public.messages" in sql.split("WHERE", 1)[0]:
            assert "messages.created_at <=" in sql and "messages.deleted_at IS NULL" in sql
            live = [m for m in self.messages if m.at <= REF_BOUND[0]]
            return _Rows([(m.id,) for m in sorted(live, key=lambda m: -m.at.timestamp())][: hc.OVERVIEW_MESSAGES])
        raise AssertionError(f"unexpected statement: {sql}")

    async def scalar(self, *_a: Any, **_k: Any) -> Any:
        raise AssertionError("no reference time lookup expected")


REF_BOUND = [REF]  # the time bound FakeStore applies; set per test to the reference time


def _use(monkeypatch: pytest.MonkeyPatch, store: FakeStore) -> None:
    @asynccontextmanager
    async def search_db(_name: str, *, budget_ms: int | None = None):
        yield store

    monkeypatch.setattr(hc, "search_db", search_db)


async def _overview(**kw: Any) -> str:
    kw.setdefault("reference_time", REF)
    REF_BOUND[0] = kw["reference_time"]
    return await hc.overview_peer_context("ws1", observer="user", observed="user", **kw)


CURRENT = Fact("f-new", "Works night shifts at the depot", day(20), derived=2)
OLD = Fact("f-old", "Works day shifts at the bakery", day(2), derived=9,
           valid_to=day(20), superseded_by="f-new")
OTHER = Fact("f-dog", "Has a dog called Pip", day(10), derived=5)


@pytest.mark.asyncio
async def test_a_superseded_fact_is_never_shown_as_current(monkeypatch: pytest.MonkeyPatch):
    store = FakeStore([CURRENT, OLD, OTHER], [Msg("m1", "long day again", day(25))])
    _use(monkeypatch, store)
    text = await _overview()
    lines = text.splitlines()
    earlier = lines.index("Earlier facts, no longer current (date said to date replaced):")
    assert any("bakery" in ln for ln in lines[earlier:])
    assert not any("bakery" in ln for ln in lines[:earlier])
    assert "- [2026-11-20, 11 days ago] Works night shifts at the depot" in text
    assert lines[0].startswith("Latest known facts")
    assert 'Past messages from user:' in text and '"long day again"' in text


@pytest.mark.asyncio
async def test_the_budget_holds(monkeypatch: pytest.MonkeyPatch):
    facts = [Fact(f"f{i}", f"Fact number {i} about the user's week and plans", day(1 + i % 28), derived=i % 4)
             for i in range(60)]
    _use(monkeypatch, FakeStore(facts, [Msg(f"m{i}", "x" * 200, day(1 + i)) for i in range(20)]))
    small = await _overview(max_tokens=150)
    assert 0 < approx_tokens(small) <= 150
    default = await _overview()
    assert approx_tokens(default) <= settings.TEMPORAL.DEFAULT_MAX_TOKENS
    assert len(default) > len(small)


@pytest.mark.asyncio
async def test_reference_time_bounds_and_ages(monkeypatch: pytest.MonkeyPatch):
    store = FakeStore([CURRENT, OTHER], [Msg("m1", "first", day(5)), Msg("m2", "later", day(25))])
    _use(monkeypatch, store)
    text = await _overview(reference_time=day(15))
    assert "night shifts" not in text and '"later"' not in text  # said after the reference time
    assert "- [2026-11-10, 5 days ago] Has a dog called Pip" in text
    assert '"first"' in text
    assert "2026-11-15" in store.sql[0]  # the bound is in the statement itself


@pytest.mark.asyncio
async def test_recent_and_much_derived_facts_both_rank():
    old_core = Fact("core", "Quit drinking after a hospital stay", day(1, 6), derived=30)
    recent = [Fact(f"r{i}", f"Recent detail {i}", day(20 + i), derived=1) for i in range(8)]
    REF_BOUND[0] = REF
    fact_scores, _ = await hc._overview_scores(FakeStore([old_core, *recent], []), "ws1", "user", "user", REF)
    ranked = hc.kw.ranked(fact_scores)
    # core is in both lists; r7 leads the recent list; the other recent ones follow.
    assert ranked[:2] == ["core", "r7"]


def _opts(**kw: Any) -> peers.PeerContextOptions:
    return peers.PeerContextOptions(max_conclusions=20, search_top_k=20, max_tokens=800,
                                    reference_time=REF, **kw)


def _route(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    calls: dict[str, Any] = {"embed": 0}

    class _Embedder:
        def truncate_to_token_limit(self, q: str) -> str:
            return q

        async def embed(self, _q: str) -> list[float]:
            calls["embed"] += 1
            return [0.0] * 3

    async def overview(*_a: Any, **kw: Any) -> str:
        calls["overview"] = kw
        return "OVERVIEW"

    async def hybrid(*_a: Any, **kw: Any) -> str:
        calls["hybrid"] = kw
        return "HYBRID"

    class _Rep:
        def format_as_markdown(self) -> str:
            return "UPSTREAM"

    async def upstream(*_a: Any, **kw: Any) -> _Rep:
        calls["upstream"] = kw
        return _Rep()

    async def card(*_a: Any, **_k: Any) -> None:
        return None

    @asynccontextmanager
    async def tracked_db(*_a: Any, **_k: Any):
        yield None

    monkeypatch.setattr(peers, "embedding_client", _Embedder())
    monkeypatch.setattr(peers, "overview_peer_context", overview)
    monkeypatch.setattr(peers, "hybrid_peer_context", hybrid)
    monkeypatch.setattr(peers.crud, "get_working_representation", upstream)
    monkeypatch.setattr(peers.crud, "get_peer_card", card)
    monkeypatch.setattr(peers, "tracked_db", tracked_db)
    monkeypatch.setattr(peers, "emit", lambda *_a, **_k: None)
    return calls


@pytest.mark.asyncio
async def test_hybrid_without_a_query_takes_the_overview_and_embeds_nothing(monkeypatch: pytest.MonkeyPatch):
    calls = _route(monkeypatch)
    monkeypatch.setattr(settings.TEMPORAL, "DEFAULT_RETRIEVAL", "hybrid")
    out = await peers._peer_context("ws1", "user", _opts())
    assert out.representation == "OVERVIEW"
    assert calls["embed"] == 0 and "hybrid" not in calls and "upstream" not in calls
    assert calls["overview"]["max_tokens"] == 800 and calls["overview"]["reference_time"] == REF


@pytest.mark.asyncio
async def test_a_query_still_takes_the_hybrid_recall(monkeypatch: pytest.MonkeyPatch):
    calls = _route(monkeypatch)
    monkeypatch.setattr(settings.TEMPORAL, "DEFAULT_RETRIEVAL", "hybrid")
    out = await peers._peer_context("ws1", "user", _opts(search_query="how was the shift"))
    assert out.representation == "HYBRID"
    assert calls["embed"] == 1 and "overview" not in calls and "upstream" not in calls


@pytest.mark.asyncio
async def test_upstream_mode_is_unchanged(monkeypatch: pytest.MonkeyPatch):
    calls = _route(monkeypatch)
    monkeypatch.setattr(settings.TEMPORAL, "DEFAULT_RETRIEVAL", "hybrid")
    out = await peers._peer_context("ws1", "user", _opts(retrieval="upstream"))
    assert out.representation == "UPSTREAM"
    assert "overview" not in calls and "hybrid" not in calls
    assert calls["upstream"]["max_observations"] == 20 and calls["upstream"]["include_semantic_query"] is None
