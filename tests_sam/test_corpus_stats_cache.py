"""BM25 corpus statistics are read once per corpus per TTL, not per recall.

The count/avg(length(to_tsvector(content))) pass parses every row of the peer's corpus. Two recalls
on one corpus within the TTL must run it once; a new TTL window or another corpus runs it again.
"""

from typing import Any

import pytest
from sqlalchemy import func, literal

from src.crud import hybrid_context as hc


class _Db:
    def __init__(self) -> None:
        self.calls = 0

    async def execute(self, *_a: Any, **_k: Any) -> Any:
        self.calls += 1

        class _R:
            def one(self) -> tuple[int, float]:
                return (10, 4.0)

        return _R()


@pytest.mark.asyncio
async def test_corpus_stats_cached_per_corpus(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(hc, "_corpus_stats", {})
    db = _Db()
    tsv = func.to_tsvector("english", literal("x"))
    key = ("facts", "default", "ws", "user", "user")
    assert await hc._corpus_stats_for(db, key, tsv, []) == (10, 4.0)
    assert await hc._corpus_stats_for(db, key, tsv, []) == (10, 4.0)
    assert db.calls == 1
    await hc._corpus_stats_for(db, ("facts", "default", "ws2", "user", "user"), tsv, [])
    assert db.calls == 2
    clock = [1e9]
    monkeypatch.setattr(hc.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(hc, "_corpus_stats", {})
    await hc._corpus_stats_for(db, key, tsv, [])
    clock[0] += hc.CORPUS_STATS_TTL_S + 1
    await hc._corpus_stats_for(db, key, tsv, [])
    assert db.calls == 4
    await hc._corpus_stats_for(db, None, tsv, [])
    await hc._corpus_stats_for(db, None, tsv, [])
    assert db.calls == 6


class _SeqDb:
    """Answers each execute in turn: keyword rows (.all()) or corpus stats (.one())."""

    def __init__(self, answers: list[Any]) -> None:
        self.answers = answers
        self.calls = 0

    async def execute(self, *_a: Any, **_k: Any) -> Any:
        ans = self.answers[self.calls]
        self.calls += 1

        class _R:
            def all(self) -> list[Any]:
                return ans

            def one(self) -> Any:
                return ans

        return _R()


@pytest.mark.asyncio
async def test_corpus_growth_inside_ttl_keeps_every_match_positive(
    monkeypatch: pytest.MonkeyPatch,
):
    from src import models

    monkeypatch.setattr(hc, "_corpus_stats", {})
    key = ("facts", "default", "ws", "user", "user")
    D = models.Document
    # First recall: the corpus has 2 rows, both with the word; the stats get cached.
    first = _SeqDb([[("a", "'naltrexon':1"), ("b", "'naltrexon':1 'dose':2")], (2, 2.0)])
    await hc._keyword_ranks(first, D.id, D.content, D.content_tsv, [], ["naltrexon"], {}, stats_key=key)
    # A backfill adds rows inside the TTL: now 4 rows match and the corpus has 50.
    rows = [("a", "'naltrexon':1"), ("b", "'naltrexon':1 'dose':2"),
            ("c", "'naltrexon':1 'week':2"), ("d", "'naltrexon':1 'sleep':2")]
    second = _SeqDb([rows, (50, 2.0)])
    scores, _ = await hc._keyword_ranks(
        second, D.id, D.content, D.content_tsv, [], ["naltrexon"], {}, stats_key=key
    )
    assert set(scores) == {"a", "b", "c", "d"}
    assert all(v > 0 for v in scores.values()), scores
    assert second.calls == 2, "the stale count was not read again"


@pytest.mark.asyncio
async def test_fresh_count_below_what_the_caller_saw_is_clamped(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(hc, "_corpus_stats", {})
    db = _Db()  # the stats read answers n=10 (rows deleted since the caller's read)
    tsv = func.to_tsvector("english", literal("x"))
    n, _ = await hc._corpus_stats_for(db, ("facts", "t", "ws", "u", "u"), tsv, [], at_least=12)
    assert n == 12
