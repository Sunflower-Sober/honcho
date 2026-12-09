# ruff: noqa: F811 - the fixtures imported from test_temporal_lease are parameters here
"""Rows per supersede judge call (TEMPORAL_SUPERSEDE_ROWS_PER_CALL), against a real Postgres.

The setting sets the rows one run reads and judges, for the backlog pass, the sweep and a bulk
import alike; a pass still covers PASS_ROWS rows. Synthetic facts and a fake judge only."""

from typing import Any

import pytest
from pydantic import ValidationError
from sqlalchemy.ext.asyncio import AsyncSession

from src.config import TemporalSettings, settings
from src.crud import temporal_facts as T
from tests.crud.test_temporal_lease import (  # noqa: F401 - fixtures
    add_fact,
    closed_by,
    llm,
    make_collection,
    no_attempt_pauses,
    prompts,
    state,
    unit,
)


async def pending_rows(db: AsyncSession, n: int, *, start_age: int = 1000) -> tuple[str, list[str]]:
    """A collection with one processed fact and ``n`` pending facts near it, oldest first."""
    ws, _o, _u = await make_collection(db)
    await add_fact(db, ws, "user eats breakfast", unit(0), processed=True)
    ids = [await add_fact(db, ws, f"user eats breakfast at {k}", unit(0, 0.1 + k / 2000), processed=False,
                          age_min=start_age - k) for k in range(n)]
    await db.commit()
    return ws, ids


def test_default_is_today_and_bounds_hold(monkeypatch: pytest.MonkeyPatch):
    assert TemporalSettings().SUPERSEDE_ROWS_PER_CALL == 100
    assert T.max_runs() == 20  # PASS_ROWS / 100: the pass bound before the setting
    monkeypatch.setenv("TEMPORAL_SUPERSEDE_ROWS_PER_CALL", "10")
    assert TemporalSettings().SUPERSEDE_ROWS_PER_CALL == 10
    for bad in ("0", "101"):
        monkeypatch.setenv("TEMPORAL_SUPERSEDE_ROWS_PER_CALL", bad)
        with pytest.raises(ValidationError):
            TemporalSettings()


@pytest.mark.parametrize(("rows", "calls"), [(1, 1), (7, 1), (10, 10), (25, 4), (100, 25), (2000, 1)])
def test_a_pass_covers_pass_rows_whatever_the_batch(monkeypatch: pytest.MonkeyPatch, rows: int, calls: int):
    monkeypatch.setattr(settings.TEMPORAL, "SUPERSEDE_ROWS_PER_CALL", calls)
    assert T.max_runs() * calls >= T.PASS_ROWS
    assert (T.max_runs() - 1) * calls < T.PASS_ROWS


async def test_backlog_judges_rows_per_call_in_said_order(
        db_session: AsyncSession, llm: dict[str, Any], prompts: list[Any], monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(settings.TEMPORAL, "SUPERSEDE_ROWS_PER_CALL", 10)
    ws, ids = await pending_rows(db_session, 25)
    r = await T.apply_temporal_backlog(ws, observer="u", observed="u")
    assert r.processed == 25 and not r.failed
    assert llm["calls"] == 3
    assert [len(judged) for judged, _old in prompts] == [10, 10, 5]
    assert [p.id for judged, _old in prompts for p in judged] == ids  # oldest said first, each once
    assert not any(s[0] for s in (await state(db_session, ids)).values())


async def test_default_still_judges_up_to_100_rows_a_call(
        db_session: AsyncSession, llm: dict[str, Any], prompts: list[Any]):
    ws, _ids = await pending_rows(db_session, 150)
    r = await T.apply_temporal_backlog(ws, observer="u", observed="u")
    assert r.processed == 150
    assert [len(judged) for judged, _old in prompts] == [100, 50]


async def test_a_small_batch_still_drains_more_than_20_runs_in_one_pass(
        db_session: AsyncSession, llm: dict[str, Any], prompts: list[Any], monkeypatch: pytest.MonkeyPatch):
    """With the old fixed 20 runs a pass, 2 rows a call would have left 40 of 50 rows to the sweep."""
    monkeypatch.setattr(settings.TEMPORAL, "SUPERSEDE_ROWS_PER_CALL", 2)
    monkeypatch.setattr(T, "PASS_ROWS", 60)
    ws, _ids = await pending_rows(db_session, 50)
    r = await T.apply_temporal_backlog(ws, observer="u", observed="u")
    assert r.processed == 50 and llm["calls"] == 25


async def test_rows_past_the_pass_bound_stay_pending_for_the_sweep(
        db_session: AsyncSession, llm: dict[str, Any], monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(settings.TEMPORAL, "SUPERSEDE_ROWS_PER_CALL", 5)
    monkeypatch.setattr(T, "PASS_ROWS", 10)
    ws, ids = await pending_rows(db_session, 13)
    r = await T.apply_temporal_backlog(ws, observer="u", observed="u")
    assert r.processed == 10 and llm["calls"] == 2
    s = await state(db_session, ids)
    assert [s[i][0] for i in ids] == [False] * 10 + [True] * 3  # the newest wait


async def test_a_fact_judged_in_a_later_call_closes_one_from_an_earlier_call(
        db_session: AsyncSession, llm: dict[str, Any], prompts: list[Any], monkeypatch: pytest.MonkeyPatch):
    """Split into one-row calls, the earlier value is done (processed, current) when the later
    fact is judged, so it is a normal candidate and still gets closed."""
    monkeypatch.setattr(settings.TEMPORAL, "SUPERSEDE_ROWS_PER_CALL", 1)
    ws, _o, _u = await make_collection(db_session)
    york = await add_fact(db_session, ws, "user lives in York", unit(3, 0.0, 4), processed=False, age_min=300)
    leeds = await add_fact(db_session, ws, "user moved to Leeds", unit(3, 0.1, 4), processed=False, age_min=100)
    await db_session.commit()

    def judge():
        judged, olds = prompts[-1]
        if judged[0].id != leeds:
            return T.SupersedeOutput(closes=[])
        o_at = [i + 1 for i, x in enumerate(olds) if x.id == york]
        return T.SupersedeOutput(closes=[T.SupersedeChoice(new=1, old=o_at)] if o_at else [])

    llm["behaviour"] = judge
    r = await T.apply_temporal_backlog(ws, observer="u", observed="u")
    assert r.processed == 2 and r.closed == 1
    assert [[p.id for p in judged] for judged, _old in prompts] == [[leeds]]  # York had no candidate
    assert await closed_by(db_session, york) == leeds


async def test_sweep_uses_the_same_batch(
        db_session: AsyncSession, llm: dict[str, Any], prompts: list[Any], monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(settings.TEMPORAL, "SUPERSEDE_ROWS_PER_CALL", 4)
    _ws, ids = await pending_rows(db_session, 9)
    assert await T.sweep_pending() >= 1
    mine = [[p.id for p in judged] for judged, _old in prompts if judged[0].id in ids]
    assert mine == [ids[:4], ids[4:8], ids[8:]]


async def test_a_failed_call_counts_an_attempt_only_on_its_own_rows(
        db_session: AsyncSession, llm: dict[str, Any], prompts: list[Any], monkeypatch: pytest.MonkeyPatch):
    """A failure in one small call leaves that call's rows pending and stops the pass; rows of
    earlier calls are done, later ones are untouched."""
    monkeypatch.setattr(settings.TEMPORAL, "SUPERSEDE_ROWS_PER_CALL", 3)
    ws, ids = await pending_rows(db_session, 9)
    from tests.crud.test_temporal_lease import json_error

    def second_fails():  # every attempt of the second call
        judged, _old = prompts[-1]
        return json_error() if judged[0].id == ids[3] else T.SupersedeOutput(closes=[])

    llm["behaviour"] = second_fails
    r = await T.apply_temporal_backlog(ws, observer="u", observed="u")
    assert r.failed
    s = await state(db_session, ids)
    assert [s[i][0] for i in ids] == [False] * 3 + [True] * 6
    assert [s[i][2] for i in ids] == [0] * 3 + [1] * 3 + [0] * 3


async def test_runs_take_rows_in_said_order_not_ingest_order(
        db_session: AsyncSession, llm: dict[str, Any], prompts: list[Any], monkeypatch: pytest.MonkeyPatch):
    """A bulk or parallel import creates facts out of said order: runs still go oldest said first,
    and a row with no said time goes last."""
    import datetime as dt

    from sqlalchemy import text

    monkeypatch.setattr(settings.TEMPORAL, "SUPERSEDE_ROWS_PER_CALL", 2)
    ws, _o, _u = await make_collection(db_session)
    await add_fact(db_session, ws, "user eats breakfast", unit(0), processed=True)
    now = dt.datetime.now(dt.UTC)
    # created newest-first: ingest order is the reverse of said order
    ids = [await add_fact(db_session, ws, f"user eats breakfast at {k}", unit(0, 0.1 + k / 2000), processed=False,
                          age_min=10 + k, said=now - dt.timedelta(days=10 - k)) for k in range(5)]
    unknown = await add_fact(db_session, ws, "user eats breakfast late", unit(0, 0.12), processed=False, age_min=500)
    await db_session.execute(text("UPDATE documents SET internal_metadata = internal_metadata - 'message_created_at' "
                                  "WHERE id = :i"), {"i": unknown})
    await db_session.commit()
    r = await T.apply_temporal_backlog(ws, observer="u", observed="u")
    assert r.processed == 6
    assert [[p.id for p in judged] for judged, _old in prompts] == [ids[:2], ids[2:4], [ids[4], unknown]]


async def test_out_of_order_ingest_still_judges_the_later_value_against_the_earlier(
        db_session: AsyncSession, llm: dict[str, Any], prompts: list[Any], monkeypatch: pytest.MonkeyPatch):
    """One row a call, the later value ingested first: in said order the earlier value is done
    when the later one is judged, so the judge sees it as OLD and closes it."""
    import datetime as dt

    monkeypatch.setattr(settings.TEMPORAL, "SUPERSEDE_ROWS_PER_CALL", 1)
    ws, _o, _u = await make_collection(db_session)
    now = dt.datetime.now(dt.UTC)
    leeds = await add_fact(db_session, ws, "user moved to Leeds", unit(3, 0.1, 4), processed=False, age_min=300,
                           said=now - dt.timedelta(days=1))
    york = await add_fact(db_session, ws, "user lives in York", unit(3, 0.0, 4), processed=False, age_min=100,
                          said=now - dt.timedelta(days=30))
    await db_session.commit()

    def judge():
        judged, olds = prompts[-1]
        o_at = [i + 1 for i, x in enumerate(olds) if x.id == york]
        ok = judged[0].id == leeds and o_at
        return T.SupersedeOutput(closes=[T.SupersedeChoice(new=1, old=o_at)] if ok else [])

    llm["behaviour"] = judge
    await T.apply_temporal_backlog(ws, observer="u", observed="u")
    assert [[p.id for p in judged] for judged, _old in prompts] == [[leeds]]
    assert await closed_by(db_session, york) == leeds
