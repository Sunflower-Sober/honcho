# ruff: noqa: F811 - pytest fixtures imported by name
"""On a real database: same-subject facts become supersede candidates whatever their distance, and
the re-judge sweep counts in a dry run and writes when applied."""

import datetime as dt
import re
from typing import Any

import pytest
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from src import models
from src.config import settings
from src.crud import subject_keys as sk
from src.crud import temporal_facts as tf
from src.crud import temporal_rejudge as rj
from tests.crud.test_temporal_lease import (  # noqa: F401 - pytest fixtures imported by name
    FakeResponse,
    add_fact,
    closed_by,
    llm,
    make_collection,
    no_attempt_pauses,
    prompts,
    unit,
)


async def _subject(db: AsyncSession, row: str, key: str) -> None:
    await db.execute(update(models.Document).where(
        models.Document.tenant_id == models.scoped_tenant_id(), models.Document.id == row).values(
        internal_metadata=models.Document.internal_metadata.op("||")({"subject": key})))


async def _run(ws: str, o: str, u: str) -> None:
    token = await tf.take_lease(ws, o, u)
    assert token
    try:
        await tf.apply_temporal(ws, observer=o, observed=u, lease=token)
    finally:
        await tf.release_lease(ws, o, u, token)


@pytest.mark.parametrize("n", [0, 4])
async def test_a_far_same_subject_fact_is_a_candidate_only_when_on(
    db_session: AsyncSession, llm: dict[str, Any], prompts: list[Any], monkeypatch: pytest.MonkeyPatch, n: int
) -> None:
    monkeypatch.setattr(settings.TEMPORAL, "SUPERSEDE_SUBJECT_CANDIDATES", n)
    ws, o, u = await make_collection(db_session)
    job = await add_fact(db_session, ws, "u works at the bakery", unit(0), processed=True)
    pet = await add_fact(db_session, ws, "u has a dog", unit(2), processed=True)
    near = await add_fact(db_session, ws, "u likes bread", unit(1, 0.3), processed=True)
    new = await add_fact(db_session, ws, "u got fired", unit(1), processed=False)
    await _subject(db_session, job, "job")
    await _subject(db_session, pet, "pet: rex")
    await _subject(db_session, new, "job")
    await db_session.commit()
    llm["behaviour"] = lambda: tf.SupersedeOutput(closes=[tf.SupersedeChoice(new=1, old=[1])])
    await _run(ws, o, u)
    judged, olds = prompts[-1]
    ids = [x.id for x in olds]
    if n:
        assert job in ids and pet not in ids and near in ids
        assert await closed_by(db_session, job) == new or await closed_by(db_session, near) == new
    else:
        assert ids == [near]


async def test_rejudge_dry_run_writes_nothing_and_apply_writes(
    db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws, o, u = await make_collection(db_session)
    job = await add_fact(db_session, ws, "u works at the bakery", unit(0), processed=True)
    pet = await add_fact(db_session, ws, "u has a dog", unit(2), processed=True)
    new = await add_fact(db_session, ws, "u got fired", unit(1), processed=True)
    # said order: job, pet, new
    D = models.Document
    for k, row in enumerate((job, pet, new)):
        await db_session.execute(update(D).where(D.tenant_id == models.scoped_tenant_id(), D.id == row).values(
            recorded_at=D.recorded_at + dt.timedelta(days=k),
            valid_from=D.valid_from + dt.timedelta(days=k)))
    await db_session.commit()

    async def tag(**kw: Any) -> FakeResponse:
        keys = {"bakery": "job", "dog": "pet: rex", "fired": "job"}
        lines = [line for line in kw["prompt"].splitlines() if re.match(r"F\d+: ", line)]
        return FakeResponse(sk.SubjectTags(subjects=[
            sk.SubjectTag(n=i + 1, subject=next(v for k, v in keys.items() if k in line))
            for i, line in enumerate(lines)]))

    judged: list[str] = []

    async def judge(**kw: Any) -> FakeResponse:
        judged.append(kw["prompt"])
        return FakeResponse(tf.SupersedeOutput(closes=[tf.SupersedeChoice(new=1, old=[1])]))

    monkeypatch.setattr(sk, "honcho_llm_call", tag)
    monkeypatch.setattr(rj, "honcho_llm_call", judge)
    dry = await rj.rejudge_collection(ws, o, u, dry_run=True, calls_per_minute=0)
    assert [(c.closed, c.closer) for c in dry.closes] == [(job, new)] and dry.written == 0
    assert await closed_by(db_session, job) is None
    meta = (await db_session.execute(select(D.internal_metadata).where(D.id == job))).scalar_one()
    await db_session.commit()
    assert "subject" not in (meta or {})  # a dry run stores no subject key either

    applied = await rj.rejudge_collection(ws, o, u, dry_run=False, calls_per_minute=0)
    assert applied.written == 1
    assert await closed_by(db_session, job) == new
    assert await closed_by(db_session, pet) is None
    keys = dict((await db_session.execute(
        select(D.id, D.internal_metadata["subject"].astext).where(D.id.in_([job, pet, new])))).all())
    await db_session.commit()
    assert keys == {job: "job", pet: "pet: rex", new: "job"}
    assert len(judged) == 2  # one call per sweep: only the last fact has a candidate (by subject)
