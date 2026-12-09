"""sam-temporal: the supersede step's collection lease, its exit paths and the sweep, against a real
Postgres."""

import asyncio
import datetime as dt
import logging
import math
from typing import Any

import pytest
from nanoid import generate as generate_nanoid
from sqlalchemy import select, text, update
from sqlalchemy.ext.asyncio import AsyncSession

from src import models
from src.crud import temporal_facts as T

DIM = 1536


def unit(i: int, mix: float = 0.0, j: int = 1) -> list[float]:
    """A unit vector on axis i, turned towards axis j by `mix` (cosine distance 1 - cos)."""
    v = [0.0] * DIM
    v[i] = math.cos(mix)
    v[j] += math.sin(mix)
    return v


class FakeResponse:
    def __init__(self, content: Any):
        self.content, self.input_tokens, self.output_tokens = content, 0, 0


async def make_collection(db: AsyncSession) -> tuple[str, str, str]:
    ws = str(generate_nanoid())
    db.add(models.Workspace(name=ws))
    db.add(models.Peer(name="u", workspace_name=ws))
    await db.flush()
    db.add(models.Collection(workspace_name=ws, observer="u", observed="u"))
    await db.flush()
    return ws, "u", "u"


async def add_fact(db: AsyncSession, ws: str, content: str, emb: list[float], *, processed: bool,
                   age_min: int = 0, doc_id: str | None = None, said: dt.datetime | None = None) -> str:
    now = dt.datetime.now(dt.UTC)
    said = said or now - dt.timedelta(minutes=age_min)
    d = models.Document(workspace_name=ws, observer="u", observed="u", session_name=None, content=content,
                        level="explicit", embedding=emb, internal_metadata={"message_created_at": said.isoformat()})
    if doc_id is not None:
        d.id = doc_id
    db.add(d)
    await db.flush()
    if processed:
        await db.execute(update(models.Document).where(models.Document.tenant_id == models.scoped_tenant_id(), models.Document.id == d.id).values(
            recorded_at=now - dt.timedelta(days=30), valid_from=now - dt.timedelta(days=30)))
    if age_min:
        await db.execute(update(models.Document).where(models.Document.tenant_id == models.scoped_tenant_id(), models.Document.id == d.id).values(
            created_at=now - dt.timedelta(minutes=age_min)))
    return d.id


async def state(db: AsyncSession, ids: list[str]) -> dict[str, tuple[bool, bool, int]]:
    """id -> (pending, closed, attempts)."""
    rows = (await db.execute(select(models.Document.id, models.Document.recorded_at, models.Document.valid_to,
                                    models.Document.internal_metadata).where(models.Document.tenant_id == models.scoped_tenant_id(), models.Document.id.in_(ids)))).all()
    await db.commit()
    return {r[0]: (r[1] is None, r[2] is not None, int((r[3] or {}).get(T.ATTEMPTS_KEY) or 0)) for r in rows}


async def expire_waits(db: AsyncSession, ws: str) -> None:
    """Let rows that wait after a failed run be judged again now."""
    await db.execute(text(
        "UPDATE documents SET internal_metadata = internal_metadata - 'temporal_not_before' WHERE workspace_name = :w"),
        {"w": ws})
    await db.commit()


@pytest.fixture(autouse=True)
def no_attempt_pauses(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(T, "ATTEMPT_PAUSES_SECONDS", (0, 0), raising=False)


@pytest.fixture
def llm(monkeypatch: pytest.MonkeyPatch):
    """Replace the supersede call; `calls` records each prompt, `behaviour` decides the result."""
    box: dict[str, Any] = {"calls": 0, "behaviour": lambda: T.SupersedeOutput(closes=[])}

    async def fake(**kw: Any):
        box["calls"] += 1
        out = box["behaviour"]()
        if asyncio.iscoroutine(out):
            out = await out
        if isinstance(out, BaseException):
            raise out
        return FakeResponse(out)

    monkeypatch.setattr(T, "honcho_llm_call", fake)
    return box


def json_error() -> Exception:
    from pydantic import ValidationError

    try:
        T.SupersedeOutput.model_validate_json("{")
    except ValidationError as e:
        return e
    raise AssertionError


async def test_take_renew_release_and_expiry(db_session: AsyncSession):
    ws, o, u = await make_collection(db_session)
    await db_session.commit()
    a = await T.take_lease(ws, o, u)
    assert a and await T.take_lease(ws, o, u) is None  # a concurrent take loses
    assert await T.renew_lease(ws, o, u, a)
    await T.release_lease(ws, o, u, a)
    b = await T.take_lease(ws, o, u)
    assert b and b != a
    assert not await T.renew_lease(ws, o, u, a)  # a's lease is gone
    # An expired lease is taken over, and its old holder can no longer renew it.
    await db_session.execute(text(
        "UPDATE collections SET internal_metadata = jsonb_set(internal_metadata, '{temporal_lease,until}', '0') "
        "WHERE workspace_name = :w"), {"w": ws})
    await db_session.commit()
    c = await T.take_lease(ws, o, u)
    assert c and not await T.renew_lease(ws, o, u, b)
    await T.release_lease(ws, o, u, c)


async def test_lease_renewed_before_the_call(db_session: AsyncSession, llm: dict[str, Any]):
    ws, o, u = await make_collection(db_session)
    await add_fact(db_session, ws, "user works at the bakery", unit(0), processed=True)
    await add_fact(db_session, ws, "user quit the bakery job", unit(0, 0.3), processed=False)
    await db_session.commit()
    token = await T.take_lease(ws, o, u)
    # The lease is about to run out when the run starts (a long read before the call).
    await db_session.execute(text(
        "UPDATE collections SET internal_metadata = jsonb_set(internal_metadata, '{temporal_lease,until}', "
        "to_jsonb(extract(epoch from now()) + 5)) WHERE workspace_name = :w"), {"w": ws})
    await db_session.commit()
    seen: dict[str, float] = {}

    async def look():
        async with T.tracked_db("t", read_only=True) as db:
            seen["left"] = float(await db.scalar(text(
                "SELECT (internal_metadata -> 'temporal_lease' ->> 'until')::float - extract(epoch from now()) "
                "FROM collections WHERE workspace_name = :w"), {"w": ws}))
        return T.SupersedeOutput(closes=[])

    llm["behaviour"] = look
    r = await T.apply_temporal(ws, observer=o, observed=u, lease=token)
    assert llm["calls"] == 1 and r.processed == 1
    assert seen["left"] > T.LEASE_SECONDS - 30  # renewed right before the call
    await T.release_lease(ws, o, u, token)


async def test_fact_deleted_during_the_call_closes_nothing(db_session: AsyncSession, llm: dict[str, Any]):
    ws, o, u = await make_collection(db_session)
    old = await add_fact(db_session, ws, "user lives in York", unit(0), processed=True)
    new = await add_fact(db_session, ws, "user moved to Leeds", unit(0, 0.3), processed=False)
    await db_session.commit()

    async def delete_then_close():
        async with T.tracked_db("t") as db:
            await db.execute(update(models.Document).where(models.Document.tenant_id == models.scoped_tenant_id(), models.Document.id == new)
                             .values(deleted_at=dt.datetime.now(dt.UTC)))
            await db.commit()
        return T.SupersedeOutput(closes=[T.SupersedeChoice(new=1, old=[1])])

    llm["behaviour"] = delete_then_close
    token = await T.take_lease(ws, o, u)
    r = await T.apply_temporal(ws, observer=o, observed=u, lease=token)
    await T.release_lease(ws, o, u, token)
    assert r.closed == 0
    s = await state(db_session, [old, new])
    assert s[old] == (False, False, 0)  # still current
    assert s[new][0]  # the deleted row was not marked done


async def test_failures_count_only_judged_rows_and_only_lasting_reasons(
        db_session: AsyncSession, llm: dict[str, Any], caplog: pytest.LogCaptureFixture):
    ws, o, u = await make_collection(db_session)
    await add_fact(db_session, ws, "user drinks coffee daily", unit(0), processed=True)
    judged = await add_fact(db_session, ws, "user stopped drinking coffee", unit(0, 0.3), processed=False)
    lonely = await add_fact(db_session, ws, "user has a cat named Mo", unit(5, 0.0, 6), processed=False)
    await db_session.commit()

    async def run() -> T.TemporalResult:
        token = await T.take_lease(ws, o, u)
        try:
            return await T.apply_temporal(ws, observer=o, observed=u, lease=token)
        finally:
            await T.release_lease(ws, o, u, token)

    llm["behaviour"] = lambda: ConnectionError()  # an outage: nothing is used up
    r = await run()
    assert r.failed
    s = await state(db_session, [judged, lonely])
    assert s[judged] == (True, False, 0)
    assert s[lonely][0] is False  # no candidate: done although the call failed

    llm["behaviour"] = json_error
    for n in (1, 2):
        await run()
        assert (await state(db_session, [judged]))[judged] == (True, False, n)
        await expire_waits(db_session, ws)
    with caplog.at_level(logging.WARNING, logger="src.crud.temporal_facts"):
        await run()
    assert (await state(db_session, [judged]))[judged][0] is False  # given up after MAX_ATTEMPTS
    assert any("WITHOUT a supersede check" in m.getMessage() and judged in m.getMessage() for m in caplog.records)


async def test_busy_and_failed_holders_leave_rows_to_the_sweep(db_session: AsyncSession, llm: dict[str, Any]):
    ws, o, u = await make_collection(db_session)
    await add_fact(db_session, ws, "user plans a trip to Rome", unit(0), processed=True)
    rows = [await add_fact(db_session, ws, f"user changed the trip plan {k}", unit(0, 0.2 + k / 100), processed=False,
                           age_min=10) for k in range(3)]
    await db_session.commit()
    # Another worker holds the lease: this one returns busy and leaves its rows.
    holder = await T.take_lease(ws, o, u)
    r = await T.apply_temporal_backlog(ws, observer=o, observed=u)
    assert r.busy and all(v[0] for v in (await state(db_session, rows)).values())
    await T.release_lease(ws, o, u, holder)
    # The holder's own run fails (an outage), so it does not look again: rows stay pending...
    llm["behaviour"] = lambda: ConnectionError()  # an outage
    r = await T.apply_temporal_backlog(ws, observer=o, observed=u)
    assert r.failed and all(v[0] for v in (await state(db_session, rows)).values())
    # ...until the sweep finds the collection with its lease free and runs the step.
    assert (models.scoped_tenant_id(), ws, o, u) in await T.collections_to_sweep(limit=1000)
    llm["behaviour"] = lambda: T.SupersedeOutput(closes=[])
    assert await T.sweep_pending(limit=1000) >= 1
    assert not any(v[0] for v in (await state(db_session, rows)).values())
    assert (models.scoped_tenant_id(), ws, o, u) not in await T.collections_to_sweep(limit=1000)


async def test_failed_sweeps_back_off_and_a_clean_one_clears_it(db_session: AsyncSession, llm: dict[str, Any]):
    ws, o, u = await make_collection(db_session)
    await add_fact(db_session, ws, "user goes to meetings on Monday", unit(0), processed=True)
    await add_fact(db_session, ws, "user moved meetings to Thursday", unit(0, 0.3), processed=False, age_min=10)
    await db_session.commit()
    key = (models.scoped_tenant_id(), ws, o, u)

    async def backoff() -> dict[str, float] | None:
        async with T.tracked_db("t", read_only=True) as db:
            return await db.scalar(select(models.Collection.internal_metadata[T.BACKOFF_KEY])
                                   .where(*T._collection(ws, o, u)))

    async def expire() -> None:
        await db_session.execute(text(
            "UPDATE collections SET internal_metadata = jsonb_set(internal_metadata, '{temporal_sweep_backoff,until}', '0') "
            "WHERE workspace_name = :w"), {"w": ws})
        await db_session.commit()

    llm["behaviour"] = lambda: ConnectionError()  # an outage
    await T.sweep_pending(limit=1000)
    assert (await backoff())["wait"] == T.SWEEP_BACKOFF_FIRST_SECONDS
    assert key not in await T.collections_to_sweep(limit=1000)  # waiting
    await expire()
    await T.sweep_pending(limit=1000)
    assert (await backoff())["wait"] == 2 * T.SWEEP_BACKOFF_FIRST_SECONDS
    await expire()
    llm["behaviour"] = lambda: T.SupersedeOutput(closes=[])
    await T.sweep_pending(limit=1000)
    assert await backoff() is None
    assert key not in await T.collections_to_sweep(limit=1000)  # nothing pending


async def run_once(ws: str, o: str, u: str) -> T.TemporalResult:
    token = await T.take_lease(ws, o, u)
    try:
        return await T.apply_temporal(ws, observer=o, observed=u, lease=token)
    finally:
        await T.release_lease(ws, o, u, token)


async def test_each_attempt_is_capped_and_timeouts_give_up_at_max_timeouts(
        db_session: AsyncSession, llm: dict[str, Any], monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture):
    ws, o, u = await make_collection(db_session)
    await add_fact(db_session, ws, "user drinks tea daily", unit(0), processed=True)
    judged = await add_fact(db_session, ws, "user stopped drinking tea", unit(0, 0.3), processed=False)
    await db_session.commit()
    monkeypatch.setattr(T, "SUPERSEDE_ATTEMPT_TIMEOUT_SECONDS", 0.05)

    async def hang():
        await asyncio.sleep(5)
        return T.SupersedeOutput(closes=[])

    llm["behaviour"] = hang
    for _ in range(1, T.MAX_TIMEOUTS):
        llm["calls"] = 0
        t0 = asyncio.get_running_loop().time()
        r = await run_once(ws, o, u)
        assert r.failed and llm["calls"] == T.CALL_ATTEMPTS  # each attempt cut off on its own
        assert asyncio.get_running_loop().time() - t0 < 2
        assert (await state(db_session, [judged]))[judged] == (True, False, 0)
        await expire_waits(db_session, ws)
    with caplog.at_level(logging.WARNING, logger="src.crud.temporal_facts"):
        await run_once(ws, o, u)
    assert (await state(db_session, [judged]))[judged][0] is False  # given up after MAX_TIMEOUTS
    assert any("WITHOUT a supersede check" in m.getMessage() and "(timeout)" in m.getMessage()
               for m in caplog.records)


async def test_a_row_that_failed_does_not_hold_back_newer_rows(
        db_session: AsyncSession, llm: dict[str, Any], monkeypatch: pytest.MonkeyPatch):
    ws, o, u = await make_collection(db_session)
    await add_fact(db_session, ws, "user runs on Sundays", unit(0), processed=True)
    stuck = await add_fact(db_session, ws, "user stopped running", unit(0, 0.3), processed=False, age_min=30)
    newer = await add_fact(db_session, ws, "user runs on Saturdays now", unit(0, 0.25), processed=False)
    await db_session.execute(text(
        "UPDATE documents SET internal_metadata = internal_metadata || jsonb_build_object("
        "'temporal_attempts', 1, 'temporal_not_before', extract(epoch from now()) + 600) WHERE id = :i"),
        {"i": stuck})
    await db_session.commit()
    from src.config import settings

    monkeypatch.setattr(settings.TEMPORAL, "SUPERSEDE_ROWS_PER_CALL", 1)
    await run_once(ws, o, u)
    s = await state(db_session, [stuck, newer])
    assert s[newer][0] is False and s[stuck][0] is True  # the newer row went first


@pytest.mark.parametrize(("history_text", "history_age_min"), [
    ("user lived in Leeds", 60 * 24 * 60),  # said before the old fact: it arrived late
    ("user lived in Leeds three years ago", 0),  # said now, about a time before the old fact
])
async def test_no_self_close_by_a_fact_deleted_during_the_call(
        db_session: AsyncSession, llm: dict[str, Any], history_text: str, history_age_min: int):
    ws, o, u = await make_collection(db_session)
    old = await add_fact(db_session, ws, "user lives in York", unit(0), processed=True)
    # A run would close it by the old one.
    new = await add_fact(db_session, ws, history_text, unit(0, 0.3), processed=False, age_min=history_age_min)
    await db_session.commit()

    async def delete_old_then_close():
        async with T.tracked_db("t") as db:
            await db.execute(update(models.Document).where(models.Document.tenant_id == models.scoped_tenant_id(),
                                                           models.Document.id == old)
                             .values(deleted_at=dt.datetime.now(dt.UTC)))
            await db.commit()
        return T.SupersedeOutput(closes=[T.SupersedeChoice(new=1, old=[1])])

    llm["behaviour"] = delete_old_then_close
    r = await run_once(ws, o, u)
    assert r.closed == 0
    s = await state(db_session, [new])
    assert s[new] == (False, False, 0)  # done, and not closed by the deleted fact


async def test_sweep_skips_dead_collections_and_takes_the_oldest_first(db_session: AsyncSession):
    live_new, o, u = await make_collection(db_session)
    await add_fact(db_session, live_new, "user swims", unit(0), processed=False, age_min=30)
    live_old, _, _ = await make_collection(db_session)
    await add_fact(db_session, live_old, "user cycles", unit(0), processed=False, age_min=300)
    dead, _, _ = await make_collection(db_session)
    await add_fact(db_session, dead, "user rows", unit(0), processed=False, age_min=3000)
    await db_session.execute(update(models.Peer).where(models.Peer.tenant_id == models.scoped_tenant_id(),
                                                       models.Peer.workspace_name == dead)
                             .values(deleted_at=dt.datetime.now(dt.UTC)))
    await db_session.commit()
    tenant = models.scoped_tenant_id()
    picked = await T.collections_to_sweep(limit=1000)
    assert (tenant, dead, o, u) not in picked
    assert picked.index((tenant, live_old, o, u)) < picked.index((tenant, live_new, o, u))


async def test_sweep_lost_lease_is_no_failure_and_a_backoff_error_does_not_end_the_pass(
        db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch):
    a, o, u = await make_collection(db_session)
    await add_fact(db_session, a, "user paints", unit(0), processed=False, age_min=300)
    b, _, _ = await make_collection(db_session)
    await add_fact(db_session, b, "user sings", unit(0), processed=False, age_min=200)
    await db_session.commit()
    ran: list[str] = []
    marked: list[tuple[str, bool]] = []

    async def lost(ws: str, *, observer: str, observed: str) -> T.TemporalResult:
        ran.append(ws)
        # a: a failed run; b: another worker took the lease over
        return T.TemporalResult(failed=True, lease_lost=ws == b)

    async def backoff(ws: str, observer: str, observed: str, failed: bool) -> None:
        marked.append((ws, failed))
        if ws == a:
            raise RuntimeError("db error")

    monkeypatch.setattr(T, "apply_temporal_backlog", lost)
    monkeypatch.setattr(T, "_sweep_backoff", backoff)
    await T.sweep_pending(limit=1000)
    assert a in ran and b in ran  # the backoff error on a did not end the pass
    assert marked == [(a, True)]  # a lost lease (b) neither fails nor clears the backoff


@pytest.fixture
def prompts(monkeypatch: pytest.MonkeyPatch) -> list[tuple[list[Any], list[Any]]]:
    """Each run's (judged, old_list), in the prompt's order."""
    seen: list[tuple[list[Any], list[Any]]] = []
    real = T.supersede_prompt

    def capture(peer: str, new: list[Any], old: list[Any], *rest: Any) -> str:
        seen.append((list(new), list(old)))
        return real(peer, new, old, *rest)

    monkeypatch.setattr(T, "supersede_prompt", capture)
    return seen


async def closed_by(db: AsyncSession, row: str) -> str | None:
    r = (await db.execute(select(models.Document.valid_to, models.Document.superseded_by)
                          .where(models.Document.tenant_id == models.scoped_tenant_id(), models.Document.id == row))).one()
    await db.commit()
    return r[1] if r[0] is not None else None


@pytest.mark.parametrize(("history_text", "history_age_min"), [
    ("user lived in Leeds", 60 * 24 * 60),  # said before the old fact: it arrived late
    ("user lived in Leeds three years ago", 0),  # said now, about a time before the old fact
])
async def test_history_fact_self_closes_by_a_fact_another_new_fact_closed_in_the_same_run(
        db_session: AsyncSession, llm: dict[str, Any], prompts: list[Any], history_text: str, history_age_min: int):
    ws, o, u = await make_collection(db_session)
    old = await add_fact(db_session, ws, "user lives in York", unit(0), processed=True)
    history = await add_fact(db_session, ws, history_text, unit(0, 0.3), processed=False, age_min=history_age_min)
    moved = await add_fact(db_session, ws, "user moved to Bristol", unit(0, 0.25), processed=False)
    await db_session.commit()

    def close_old_by_both():
        judged, olds = prompts[-1]
        at = {p.id: i + 1 for i, p in enumerate(judged)}
        o_at = [i + 1 for i, x in enumerate(olds) if x.id == old]
        # "moved" first: the old fact is closed (still live) when "history" is applied
        return T.SupersedeOutput(closes=[T.SupersedeChoice(new=at[moved], old=o_at),
                                         T.SupersedeChoice(new=at[history], old=o_at)])

    llm["behaviour"] = close_old_by_both
    await run_once(ws, o, u)
    assert await closed_by(db_session, old) == moved
    assert await closed_by(db_session, history) == old  # history, though its older fact was closed


async def test_more_than_a_batch_pending_and_a_failed_batch_keep_time_order(
        db_session: AsyncSession, llm: dict[str, Any], prompts: list[Any]):
    ws, o, u = await make_collection(db_session)
    await add_fact(db_session, ws, "user eats breakfast", unit(0), processed=True)
    await add_fact(db_session, ws, "user lives in York", unit(3, 0.0, 4), processed=True)
    lives = await add_fact(db_session, ws, "user lives in Hull now", unit(3, 0.05, 4), processed=False, age_min=400)
    for k in range(T.rows_per_call() - 1):  # the rest of the first batch: all judged, all fail
        await add_fact(db_session, ws, f"user eats breakfast at {k}", unit(0, 0.1 + k / 1000), processed=False,
                       age_min=399 - k)
    for k in range(T.rows_per_call() - 1):  # a second batch of newer rows
        await add_fact(db_session, ws, f"user eats lunch at {k}", unit(0, 0.2 + k / 1000), processed=False,
                       age_min=250 - k)
    moved = await add_fact(db_session, ws, "user moved to Leeds", unit(3, 0.1, 4), processed=False, age_min=100)
    await db_session.commit()

    llm["behaviour"] = json_error
    r = await run_once(ws, o, u)
    assert r.failed

    def close_lives_by_moved():
        judged, olds = prompts[-1]
        at = {p.id: i + 1 for i, p in enumerate(judged)}
        o_at = [i + 1 for i, x in enumerate(olds) if x.id == lives]
        if moved not in at or not o_at:
            return T.SupersedeOutput(closes=[])
        return T.SupersedeOutput(closes=[T.SupersedeChoice(new=at[moved], old=o_at)])

    llm["behaviour"] = close_lives_by_moved
    r = await run_once(ws, o, u)
    assert not r.failed
    # The failed row waits, but stays a candidate for the newer batch: it is closed by "moved".
    assert await closed_by(db_session, lives) == moved
    assert (await state(db_session, [lives]))[lives][0]  # still pending: judged again after the wait


async def test_run_slots_cap_passes_across_workers(
        db_session: AsyncSession, llm: dict[str, Any], monkeypatch: pytest.MonkeyPatch):
    from src.config import settings

    monkeypatch.setattr(settings.TEMPORAL, "MAX_CONCURRENT_RUNS", 1)
    ws, o, u = await make_collection(db_session)
    await add_fact(db_session, ws, "user swims on Monday", unit(0), processed=True)
    row = await add_fact(db_session, ws, "user swims on Friday now", unit(0, 0.3), processed=False)
    await db_session.commit()
    other = "another-workers-pass"
    assert await T.take_slot(other) is not None  # another worker's pass holds the only slot
    r = await T.apply_temporal_backlog(ws, observer=o, observed=u)
    assert r.no_slot and not r.failed and llm["calls"] == 0
    assert (await state(db_session, [row]))[row][0]  # left pending
    assert await T.take_slot("third") is None
    await T.release_slot(other)
    r = await T.apply_temporal_backlog(ws, observer=o, observed=u)
    assert not r.no_slot and r.processed == 1
    assert not (await state(db_session, [row]))[row][0]
    # The pass gave its slot back, and an abandoned slot expires.
    assert await T.take_slot("fourth") is not None
    await T.release_slot("fourth")
    assert await T.take_slot("fifth") is not None
    await db_session.execute(text("UPDATE temporal_run_slots SET until = 0 WHERE token = 'fifth'"))
    await db_session.commit()
    assert await T.take_slot("sixth") is not None  # fifth was abandoned: its slot expired
    await T.release_slot("sixth")


async def test_late_judged_row_does_not_close_a_newer_fact_and_a_closed_one_is_not_judged(
        db_session: AsyncSession, llm: dict[str, Any], prompts: list[Any]):
    ws, o, u = await make_collection(db_session)
    await add_fact(db_session, ws, "user lives in York", unit(3, 0.0, 4), processed=True)
    lives = await add_fact(db_session, ws, "user lives in Hull now", unit(3, 0.05, 4), processed=False, age_min=400)
    await db_session.commit()
    llm["behaviour"] = json_error
    assert (await run_once(ws, o, u)).failed  # "lives" waits
    # Meanwhile a newer fact is learned and processed: it is current.
    moved = await add_fact(db_session, ws, "user moved to Leeds", unit(3, 0.1, 4), processed=False, age_min=100)
    await db_session.commit()

    def close_every_old():
        judged, olds = prompts[-1]
        assert not any(p.waiting for p in judged)  # waiting rows are never judged
        return T.SupersedeOutput(closes=[T.SupersedeChoice(new=i + 1, old=list(range(1, len(olds) + 1)))
                                         for i in range(len(judged))])

    llm["behaviour"] = close_every_old
    await run_once(ws, o, u)  # "moved" is judged, "lives" is only its candidate
    assert await closed_by(db_session, lives) == moved
    await expire_waits(db_session, ws)
    calls = llm["calls"]
    await run_once(ws, o, u)
    assert await closed_by(db_session, moved) is None  # the late row never closes the newer fact
    assert not (await state(db_session, [lives]))[lives][0]  # done
    assert llm["calls"] == calls  # closed already: marked done without a call


async def test_two_passes_take_slots_at_once_on_an_empty_table(
        db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch):
    from src.config import settings

    monkeypatch.setattr(settings.TEMPORAL, "MAX_CONCURRENT_RUNS", 2)
    await db_session.execute(text("DELETE FROM temporal_run_slots"))
    await db_session.commit()
    got = await asyncio.gather(T.take_slot("one"), T.take_slot("two"), T.take_slot("three"))
    assert sorted(g for g in got if g is not None) == [0, 1] and got.count(None) == 1
    for t in ("one", "two", "three"):
        await T.release_slot(t)


async def set_said(db: AsyncSession, row: str, said: dt.datetime, *, processed: bool) -> None:
    """Give a row an exact said time (recorded_at for a processed row, its cited time if pending)."""
    meta = {"message_created_at": said.isoformat()}
    values: dict[str, Any] = {"internal_metadata": meta, "created_at": said}
    if processed:
        values.update(recorded_at=said, valid_from=said)
    await db.execute(update(models.Document).where(models.Document.tenant_id == models.scoped_tenant_id(),
                                                   models.Document.id == row).values(**values))
    await db.commit()


async def test_a_late_judged_row_is_closed_by_a_newer_candidate_never_the_reverse(
        db_session: AsyncSession, llm: dict[str, Any], prompts: list[Any]):
    ws, o, u = await make_collection(db_session)
    await add_fact(db_session, ws, "user lives in York", unit(3, 0.0, 4), processed=True)
    # Starts after the newer fact's start (no history case), so only the said-time rule decides.
    lives = await add_fact(db_session, ws, "user lives in Hull from next month", unit(3, 0.05, 4), processed=False,
                           age_min=400)
    await db_session.commit()
    llm["behaviour"] = json_error
    assert (await run_once(ws, o, u)).failed  # "lives" waits
    moved = await add_fact(db_session, ws, "user moved to Leeds", unit(3, 0.1, 4), processed=False, age_min=100)
    await db_session.commit()
    llm["behaviour"] = lambda: T.SupersedeOutput(closes=[])
    await run_once(ws, o, u)  # "moved" is processed and closes nothing
    await expire_waits(db_session, ws)

    def lives_closes_moved():
        judged, olds = prompts[-1]
        at = {p.id: i + 1 for i, p in enumerate(judged)}
        o_at = [i + 1 for i, x in enumerate(olds) if x.id == moved]
        if lives not in at or not o_at:
            return T.SupersedeOutput(closes=[])
        return T.SupersedeOutput(closes=[T.SupersedeChoice(new=at[lives], old=o_at)])

    llm["behaviour"] = lives_closes_moved
    await run_once(ws, o, u)
    assert await closed_by(db_session, moved) is None  # the newer fact stays current
    assert await closed_by(db_session, lives) == moved  # the late row is the one closed
    vf, vt = (await db_session.execute(select(models.Document.valid_from, models.Document.valid_to).where(
        models.Document.tenant_id == models.scoped_tenant_id(), models.Document.id == lives))).one()
    await db_session.commit()
    assert vt >= vf  # never an interval that ends before it starts


async def test_a_candidate_said_at_the_same_time_is_closed_as_usual(db_session: AsyncSession, llm: dict[str, Any]):
    ws, o, u = await make_collection(db_session)
    t = dt.datetime.now(dt.UTC) - dt.timedelta(days=2)
    old = await add_fact(db_session, ws, "user works at the bakery", unit(0), processed=True)
    new = await add_fact(db_session, ws, "user quit the bakery", unit(0, 0.3), processed=False)
    await set_said(db_session, old, t, processed=True)
    await set_said(db_session, new, t, processed=False)
    llm["behaviour"] = lambda: T.SupersedeOutput(closes=[T.SupersedeChoice(new=1, old=[1])])
    await run_once(ws, o, u)
    assert await closed_by(db_session, old) == new
    assert await closed_by(db_session, new) is None


async def test_a_multi_run_pass_gives_its_slot_back_between_runs(
        db_session: AsyncSession, llm: dict[str, Any], monkeypatch: pytest.MonkeyPatch):
    from src.config import settings

    monkeypatch.setattr(settings.TEMPORAL, "MAX_CONCURRENT_RUNS", 1)
    monkeypatch.setattr(settings.TEMPORAL, "SUPERSEDE_ROWS_PER_CALL", 1)
    ws, o, u = await make_collection(db_session)
    await add_fact(db_session, ws, "user swims on Monday", unit(0), processed=True)
    for k in range(3):
        await add_fact(db_session, ws, f"user swims on day {k}", unit(0, 0.2 + k / 100), processed=False,
                       age_min=30 - k)
    await db_session.commit()
    seen: list[str] = []
    take, release = T.take_slot, T.release_slot

    async def spy_take(token: str):
        seen.append("take")
        return await take(token)

    async def spy_release(token: str):
        seen.append("release")
        await release(token)

    monkeypatch.setattr(T, "take_slot", spy_take)
    monkeypatch.setattr(T, "release_slot", spy_release)
    r = await T.apply_temporal_backlog(ws, observer=o, observed=u)
    assert r.processed == 3
    assert seen[:6] == ["take", "release"] * 3  # one slot per run, given back after each


async def test_a_row_closed_by_a_later_said_fact_still_closes_its_earlier_olds(
        db_session: AsyncSession, llm: dict[str, Any], prompts: list[Any]):
    ws, o, u = await make_collection(db_session)
    now = dt.datetime.now(dt.UTC)
    before = await add_fact(db_session, ws, "user works at the bakery", unit(0), processed=True)
    after = await add_fact(db_session, ws, "user works at the library", unit(0, 0.2), processed=True)
    new = await add_fact(db_session, ws, "user works at the cafe", unit(0, 0.1), processed=False)
    await set_said(db_session, before, now - dt.timedelta(days=30), processed=True)
    await set_said(db_session, new, now - dt.timedelta(days=10), processed=False)
    await set_said(db_session, after, now - dt.timedelta(days=1), processed=True)

    def later_said_first():
        judged, olds = prompts[-1]
        at = {x.id: i + 1 for i, x in enumerate(olds)}
        return T.SupersedeOutput(closes=[T.SupersedeChoice(new=1, old=[at[after], at[before]])])

    llm["behaviour"] = later_said_first
    await run_once(ws, o, u)
    assert await closed_by(db_session, new) == after  # the later-said fact closes the new row
    assert await closed_by(db_session, before) == new  # and the new row still closes the earlier one
    assert await closed_by(db_session, after) is None


async def test_a_plan_closed_before_its_date_ends_where_it_would_have_begun(
        db_session: AsyncSession, llm: dict[str, Any], prompts: list[Any]):
    """The normal close keeps valid_to >= valid_from, as the self-close does: a plan said on
    day 1 for day 31 and replaced on day 10 ends on day 31, not day 10."""
    ws, o, u = await make_collection(db_session)
    now = dt.datetime.now(dt.UTC)
    plan = await add_fact(db_session, ws, "user has a dentist visit at Corran Street", unit(0), processed=True)
    await set_said(db_session, plan, now - dt.timedelta(days=30), processed=True)
    await db_session.execute(update(models.Document).where(models.Document.tenant_id == models.scoped_tenant_id(),
                                                           models.Document.id == plan).values(valid_from=now))
    await db_session.commit()
    new = await add_fact(db_session, ws, "user cancelled the dentist visit at Corran Street", unit(0, 0.1),
                         processed=False)
    await set_said(db_session, new, now - dt.timedelta(days=20), processed=False)
    llm["behaviour"] = lambda: T.SupersedeOutput(closes=[T.SupersedeChoice(new=1, old=[1])])
    await run_once(ws, o, u)
    vf, vt, by = (await db_session.execute(select(models.Document.valid_from, models.Document.valid_to,
                                                  models.Document.superseded_by)
                                           .where(models.Document.tenant_id == models.scoped_tenant_id(),
                                                  models.Document.id == plan))).one()
    await db_session.commit()
    assert by == new and vt is not None and vt >= vf


async def test_the_earliest_said_of_two_new_facts_closes_the_old_one_whatever_the_order(
        db_session: AsyncSession, llm: dict[str, Any], prompts: list[Any]):
    ws, o, u = await make_collection(db_session)
    now = dt.datetime.now(dt.UTC)
    old = await add_fact(db_session, ws, "user works at the bakery", unit(0), processed=True)
    await set_said(db_session, old, now - dt.timedelta(days=30), processed=True)
    first = await add_fact(db_session, ws, "user works at the library", unit(0, 0.1), processed=False)
    second = await add_fact(db_session, ws, "user works at the cafe", unit(0, 0.2), processed=False)
    await set_said(db_session, first, now - dt.timedelta(days=10), processed=False)
    await set_said(db_session, second, now - dt.timedelta(days=5), processed=False)

    def later_first():
        judged, olds = prompts[-1]
        n = {x.id: i + 1 for i, x in enumerate(judged)}
        at = {x.id: i + 1 for i, x in enumerate(olds)}
        return T.SupersedeOutput(closes=[T.SupersedeChoice(new=n[second], old=[at[old]]),
                                         T.SupersedeChoice(new=n[first], old=[at[old]])])

    llm["behaviour"] = later_first
    await run_once(ws, o, u)
    assert await closed_by(db_session, old) == first


async def test_a_fact_never_closes_itself(db_session: AsyncSession, llm: dict[str, Any], prompts: list[Any],
                                          caplog: pytest.LogCaptureFixture):
    """Two facts of one run, the earlier a candidate of the later: the earlier is both NEW and OLD
    in the prompt. A judge that pairs it with itself closes nothing."""
    ws, o, u = await make_collection(db_session)
    await add_fact(db_session, ws, "user likes cooking", unit(0, 0.1), processed=True)  # soup is judged
    soup = await add_fact(db_session, ws, "user made soup", unit(0), processed=False, age_min=10)
    later = await add_fact(db_session, ws, "user froze some soup", unit(0, 0.2), processed=False, age_min=5)
    await db_session.commit()

    def pair_soup_with_itself():
        judged, olds = prompts[-1]
        at = {p.id: i + 1 for i, p in enumerate(judged)}
        o_at = [i + 1 for i, x in enumerate(olds) if x.id == soup]
        assert soup in at and o_at  # the self-pair is on offer: earlier pending rows are candidates
        return T.SupersedeOutput(closes=[T.SupersedeChoice(new=at[soup], old=o_at)])

    llm["behaviour"] = pair_soup_with_itself
    with caplog.at_level(logging.WARNING, logger="src.crud.temporal_facts"):
        r = await run_once(ws, o, u)
    assert r.self_pairs == 1 and r.closed == 0
    assert await closed_by(db_session, soup) is None
    assert await closed_by(db_session, later) is None
    assert any("dropped 1 self-pairs and skipped 0 cycle closes" in m for m in caplog.messages)
    assert not (await state(db_session, [soup]))[soup][0]  # marked done


async def test_an_earlier_pending_row_of_the_same_run_is_still_closed_by_a_later_one(
        db_session: AsyncSession, llm: dict[str, Any], prompts: list[Any]):
    """The guard drops self-pairs only: a real pair inside one run still closes, next to a
    self-pair in the same answer."""
    ws, o, u = await make_collection(db_session)
    night = await add_fact(db_session, ws, "user works night shifts", unit(0), processed=False, age_min=10)
    day = await add_fact(db_session, ws, "user moved to day shifts", unit(0, 0.2), processed=False, age_min=5)
    await db_session.commit()

    def close_night_by_day_and_day_by_itself():
        judged, olds = prompts[-1]
        at = {p.id: i + 1 for i, p in enumerate(judged)}
        o_at = {x.id: i + 1 for i, x in enumerate(olds)}
        assert night in o_at  # an earlier pending row is a candidate for the later one
        return T.SupersedeOutput(closes=[T.SupersedeChoice(new=at[day], old=[o_at[night]] +
                                                            ([o_at[day]] if day in o_at else []))])

    llm["behaviour"] = close_night_by_day_and_day_by_itself
    r = await run_once(ws, o, u)
    assert r.closed == 1
    assert await closed_by(db_session, night) == day
    assert await closed_by(db_session, day) is None


async def test_two_facts_of_one_message_never_close_each_other(
        db_session: AsyncSession, llm: dict[str, Any], prompts: list[Any]):
    """Two facts said at the same time, each judged with the other in the shared OLD list. The
    backwards pair is turned round, so the later row in the run's order closes the earlier one and
    the later one stays current."""
    ws, o, u = await make_collection(db_session)
    await add_fact(db_session, ws, "user drinks coffee", unit(0, 0.1), processed=True)  # both are judged
    a = await add_fact(db_session, ws, "user drinks tea now", unit(0), processed=False, age_min=5)
    b = await add_fact(db_session, ws, "user quit coffee", unit(0, 0.05), processed=False, age_min=5)
    same = (dt.datetime.now(dt.UTC) - dt.timedelta(minutes=5)).isoformat()  # one message: equal said_at
    await db_session.execute(text(
        "UPDATE documents SET internal_metadata = jsonb_set(internal_metadata, '{message_created_at}', "
        "to_jsonb(CAST(:t AS text))), created_at = CAST(:t AS timestamptz) WHERE id IN (:a, :b)"),
        {"t": same, "a": a, "b": b})
    # A later row puts both in the shared OLD list (each is its candidate).
    await add_fact(db_session, ws, "user likes green tea", unit(0, 0.07), processed=False, age_min=1)
    await db_session.commit()
    seen: dict[str, str] = {}

    def close_both_ways():
        judged, olds = prompts[-1]
        at = {p.id: i + 1 for i, p in enumerate(judged)}
        o_at = {x.id: i + 1 for i, x in enumerate(olds)}
        assert {a, b} <= set(at) and {a, b} <= set(o_at)
        # judged is in the run's order (said_at, then id)
        seen["first"], seen["second"] = sorted([a, b], key=lambda x: at[x])
        first, second = seen["first"], seen["second"]
        return T.SupersedeOutput(closes=[T.SupersedeChoice(new=at[second], old=[o_at[first]]),
                                         T.SupersedeChoice(new=at[first], old=[o_at[second]])])

    llm["behaviour"] = close_both_ways
    r = await run_once(ws, o, u)
    assert r.self_pairs == 0
    assert await closed_by(db_session, seen["first"]) == seen["second"]
    assert await closed_by(db_session, seen["second"]) is None


async def test_a_backwards_pair_said_later_still_closes_the_earlier_fact(
        db_session: AsyncSession, llm: dict[str, Any], prompts: list[Any]):
    """The judge pairs NEW = the earlier fact with OLD = a fact of the same run said strictly later
    (listed as OLD for a third row). The later fact closes the earlier one, as the reverse branch
    always did."""
    ws, o, u = await make_collection(db_session)
    await add_fact(db_session, ws, "user lives in York", unit(3, 0.0, 4), processed=True)  # both are judged
    earlier = await add_fact(db_session, ws, "user lives in Hull", unit(3, 0.03, 4), processed=False, age_min=30)
    later = await add_fact(db_session, ws, "user moved to Leeds", unit(3, 0.06, 4), processed=False, age_min=20)
    await add_fact(db_session, ws, "user likes Leeds", unit(3, 0.08, 4), processed=False, age_min=10)
    await db_session.commit()

    def earlier_closed_by_later_backwards():
        judged, olds = prompts[-1]
        at = {p.id: i + 1 for i, p in enumerate(judged)}
        o_at = {x.id: i + 1 for i, x in enumerate(olds)}
        assert earlier in at and later in o_at
        return T.SupersedeOutput(closes=[T.SupersedeChoice(new=at[earlier], old=[o_at[later]])])

    llm["behaviour"] = earlier_closed_by_later_backwards
    r = await run_once(ws, o, u)
    assert r.self_pairs == 0
    assert await closed_by(db_session, earlier) == later
    assert await closed_by(db_session, later) is None


@pytest.mark.parametrize("york_first", [True, False])
@pytest.mark.parametrize("judged_as", ["york_new", "leeds_new", "both"])
async def test_one_message_history_pair_is_decided_once_whatever_the_direction(
        db_session: AsyncSession, llm: dict[str, Any], prompts: list[Any], york_first: bool, judged_as: str):
    """"I live in York" and "I lived in Leeds three years ago" from one message (equal said_at; the
    run orders them by id). Whichever row the judge calls NEW, and in either run order, the pair
    gets one decision: Leeds is history, closed by York."""
    ws, o, u = await make_collection(db_session)
    said = dt.datetime.now(dt.UTC) - dt.timedelta(minutes=5)
    await add_fact(db_session, ws, "user lives in Hull", unit(3, 0.0, 4), processed=True)  # both are judged
    york_id, leeds_id = ("a" * 21, "b" * 21) if york_first else ("b" * 21, "a" * 21)
    york = await add_fact(db_session, ws, "user lives in York", unit(3, 0.03, 4), processed=False, said=said,
                          doc_id=york_id)
    leeds = await add_fact(db_session, ws, "user lived in Leeds three years ago", unit(3, 0.05, 4),
                           processed=False, said=said, doc_id=leeds_id)
    # A later row puts both in the shared OLD list.
    await add_fact(db_session, ws, "user likes York", unit(3, 0.07, 4), processed=False, age_min=1)
    await db_session.commit()

    def judge():
        judged, olds = prompts[-1]
        at = {p.id: i + 1 for i, p in enumerate(judged)}
        o_at = {x.id: i + 1 for i, x in enumerate(olds)}
        assert {york, leeds} <= set(at) and {york, leeds} <= set(o_at)
        pairs = {"york_new": [(york, leeds)], "leeds_new": [(leeds, york)],
                 "both": [(york, leeds), (leeds, york)]}[judged_as]
        return T.SupersedeOutput(closes=[T.SupersedeChoice(new=at[n], old=[o_at[x]]) for n, x in pairs])

    llm["behaviour"] = judge
    r = await run_once(ws, o, u)
    assert r.self_pairs == 0 and r.cycles_skipped == 0
    assert await closed_by(db_session, leeds) == york
    assert await closed_by(db_session, york) is None


async def test_a_close_that_would_make_a_cycle_in_the_run_is_skipped(
        db_session: AsyncSession, llm: dict[str, Any], prompts: list[Any], monkeypatch: pytest.MonkeyPatch):
    """Backstop: A closed by B, B by C and C by A (history) would be a loop; one close is
    skipped. The time rules are forced here (one pair is decided as history) because they do not
    produce such a loop on their own. A history close by a fact said before the row goes last,
    so A by B and B by C go in, and C by A would close the loop."""
    ws, o, u = await make_collection(db_session)
    await add_fact(db_session, ws, "user drinks coffee", unit(0, 0.1), processed=True)  # all are judged
    a = await add_fact(db_session, ws, "user drinks tea", unit(0), processed=False, age_min=30)
    b = await add_fact(db_session, ws, "user drinks water", unit(0, 0.03), processed=False, age_min=20)
    c = await add_fact(db_session, ws, "user drinks juice", unit(0, 0.05), processed=False, age_min=10)
    await db_session.commit()
    real = T._closes_new
    monkeypatch.setattr(T, "_closes_new", lambda new, old: (new.id, old.id) == (c, a) or real(new, old))

    def judge():
        judged, olds = prompts[-1]
        at = {p.id: i + 1 for i, p in enumerate(judged)}
        o_at = {x.id: i + 1 for i, x in enumerate(olds)}
        return T.SupersedeOutput(closes=[T.SupersedeChoice(new=at[b], old=[o_at[a]]),
                                         T.SupersedeChoice(new=at[c], old=[o_at[b]]),
                                         T.SupersedeChoice(new=at[c], old=[o_at[a]])])

    llm["behaviour"] = judge
    r = await run_once(ws, o, u)
    assert r.cycles_skipped == 1
    assert await closed_by(db_session, a) == b
    assert await closed_by(db_session, b) == c
    assert await closed_by(db_session, c) is None


async def test_a_backwards_pair_and_two_closers_of_one_row(
        db_session: AsyncSession, llm: dict[str, Any], prompts: list[Any]):
    """Both rules in one run. The judge pairs the library row with the later cafe row backwards
    (swapped: the library is closed by the cafe), and both new rows close the bakery: the
    earliest-said closer (the library) wins, whatever the model's order."""
    ws, o, u = await make_collection(db_session)
    now = dt.datetime.now(dt.UTC)
    bakery = await add_fact(db_session, ws, "user works at the bakery", unit(0), processed=True)
    await set_said(db_session, bakery, now - dt.timedelta(days=30), processed=True)
    library = await add_fact(db_session, ws, "user works at the library", unit(0, 0.1), processed=False)
    cafe = await add_fact(db_session, ws, "user works at the cafe", unit(0, 0.2), processed=False)
    later = await add_fact(db_session, ws, "user likes the cafe", unit(0, 0.25), processed=False)
    await set_said(db_session, library, now - dt.timedelta(days=10), processed=False)
    await set_said(db_session, cafe, now - dt.timedelta(days=5), processed=False)
    await set_said(db_session, later, now - dt.timedelta(days=1), processed=False)

    def judge():
        judged, olds = prompts[-1]
        n = {x.id: i + 1 for i, x in enumerate(judged)}
        at = {x.id: i + 1 for i, x in enumerate(olds)}
        assert {library, cafe} <= set(n) and {bakery, cafe} <= set(at)
        return T.SupersedeOutput(closes=[T.SupersedeChoice(new=n[cafe], old=[at[bakery]]),
                                         T.SupersedeChoice(new=n[library], old=[at[cafe], at[bakery]])])

    llm["behaviour"] = judge
    r = await run_once(ws, o, u)
    assert r.self_pairs == 0 and r.cycles_skipped == 0
    assert await closed_by(db_session, bakery) == library
    assert await closed_by(db_session, library) == cafe
    assert await closed_by(db_session, cafe) is None


async def test_a_history_closer_deleted_during_the_call_leaves_the_row_to_its_other_closer(
        db_session: AsyncSession, llm: dict[str, Any], prompts: list[Any]):
    """York (said after Leeds) would close Leeds as history, but is deleted while the call runs:
    the later fact that also closes Leeds does so, instead of Leeds staying open."""
    ws, o, u = await make_collection(db_session)
    now = dt.datetime.now(dt.UTC)
    leeds = await add_fact(db_session, ws, "user lives in Leeds", unit(0, 0.1), processed=False)
    york = await add_fact(db_session, ws, "user lives in York", unit(0), processed=True)
    flat = await add_fact(db_session, ws, "user lives in Leeds in a flat", unit(0, 0.2), processed=False)
    await set_said(db_session, leeds, now - dt.timedelta(days=20), processed=False)
    await set_said(db_session, york, now - dt.timedelta(days=5), processed=True)
    await set_said(db_session, flat, now - dt.timedelta(days=3), processed=False)

    async def delete_york_then_judge():
        judged, olds = prompts[-1]
        n = {x.id: i + 1 for i, x in enumerate(judged)}
        at = {x.id: i + 1 for i, x in enumerate(olds)}
        assert {leeds, flat} <= set(n) and {york, leeds} <= set(at)
        async with T.tracked_db("t") as db:
            await db.execute(update(models.Document).where(models.Document.tenant_id == models.scoped_tenant_id(),
                                                           models.Document.id == york)
                             .values(deleted_at=dt.datetime.now(dt.UTC)))
            await db.commit()
        return T.SupersedeOutput(closes=[T.SupersedeChoice(new=n[leeds], old=[at[york]]),
                                         T.SupersedeChoice(new=n[flat], old=[at[leeds]])])

    llm["behaviour"] = delete_york_then_judge
    await run_once(ws, o, u)
    assert await closed_by(db_session, leeds) == flat
    assert await closed_by(db_session, flat) is None


async def test_a_correction_beats_a_history_close_by_a_fact_said_before_the_row(
        db_session: AsyncSession, llm: dict[str, Any], prompts: list[Any]):
    """York (day 1), then "lived in Leeds three years ago" (day 10: history, closed by York), then
    a correction of the Leeds fact (day 15) that closes it: Leeds points to its correction."""
    ws, o, u = await make_collection(db_session)
    now = dt.datetime.now(dt.UTC)
    york = await add_fact(db_session, ws, "user lives in York", unit(0), processed=True)
    leeds = await add_fact(db_session, ws, "user lived in Leeds three years ago", unit(0, 0.1), processed=False)
    fix = await add_fact(db_session, ws, "user lived in Leeds in a flat, not a house", unit(0, 0.2),
                         processed=False)
    await set_said(db_session, york, now - dt.timedelta(days=30), processed=True)
    await set_said(db_session, leeds, now - dt.timedelta(days=20), processed=False)
    await set_said(db_session, fix, now - dt.timedelta(days=15), processed=False)

    def judge():
        judged, olds = prompts[-1]
        n = {x.id: i + 1 for i, x in enumerate(judged)}
        at = {x.id: i + 1 for i, x in enumerate(olds)}
        assert {leeds, fix} <= set(n) and {york, leeds} <= set(at)
        return T.SupersedeOutput(closes=[T.SupersedeChoice(new=n[leeds], old=[at[york]]),
                                         T.SupersedeChoice(new=n[fix], old=[at[leeds]])])

    llm["behaviour"] = judge
    r = await run_once(ws, o, u)
    assert r.cycles_skipped == 0
    assert await closed_by(db_session, leeds) == fix
    assert await closed_by(db_session, york) is None
    assert await closed_by(db_session, fix) is None


async def test_take_slot_does_not_wait_for_a_run_writing_its_slot(
        db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch):
    """A run's write renews its slot row early and keeps it locked until it commits. Taking another
    slot meanwhile must not wait for that write."""
    from src.config import settings

    monkeypatch.setattr(settings.TEMPORAL, "MAX_CONCURRENT_RUNS", 2)
    assert await T.take_slot("writer") is not None
    # The writer's transaction: renew its slot and stay open.
    await db_session.execute(text(
        "UPDATE temporal_run_slots SET until = extract(epoch from now()) + 60 WHERE token = 'writer'"))
    try:
        got = await asyncio.wait_for(T.take_slot("other"), timeout=3)
        assert got is not None
    finally:
        await db_session.rollback()
    await T.release_slot("other")
    await T.release_slot("writer")
