"""Recall starts its database work while the query embedding is in flight: the statements that do
not need the vector run first, the vector waits are last, and the result is the same as with the
vector given up front."""

import asyncio
import datetime as dt

import pytest

from src.crud import hybrid_context as hc


@pytest.mark.asyncio
async def test_query_vector_waits_once():
    calls = {"n": 0}

    async def embed() -> list[float]:
        calls["n"] += 1
        await asyncio.sleep(0.01)
        return [1.0, 0.0]

    qv = hc.QueryVector(asyncio.ensure_future(embed()))
    assert await asyncio.gather(qv.get(), qv.get()) == [[1.0, 0.0], [1.0, 0.0]]
    assert calls["n"] == 1
    assert await hc.QueryVector(None).get() is None
    assert await hc.QueryVector([0.5]).get() == [0.5]


@pytest.mark.asyncio
async def test_keyword_and_recent_lists_run_before_the_vector_arrives(
    monkeypatch: pytest.MonkeyPatch,
):
    order: list[str] = []
    gate = asyncio.Event()

    async def keyword(*_a: object, **_k: object) -> tuple[dict[str, float], list[str]]:
        order.append("keyword")
        return {}, []

    class Db:
        async def execute(self, stmt: object) -> object:
            order.append("vector" if "<=>" in str(stmt) else "other")

            class R:
                def all(self) -> list[object]:
                    return []

            return R()

    async def embedding() -> list[float]:
        await gate.wait()
        order.append("embedding")
        return [0.0] * 1536

    monkeypatch.setattr(hc, "_keyword_ranks", keyword)
    task = asyncio.ensure_future(embedding())
    run = asyncio.ensure_future(
        hc._fact_candidates(
            Db(),
            "ws",
            "u",
            "u",
            "q",
            hc.QueryVector(task),
            dt.datetime.now(dt.UTC),
            [],
            {},
        )  # type: ignore[arg-type]
    )
    await asyncio.sleep(0.05)
    assert order == [
        "keyword",
        "other",
    ]  # keyword and recency lists done, vector waiting
    gate.set()
    await run
    assert order == ["keyword", "other", "embedding", "vector"]
