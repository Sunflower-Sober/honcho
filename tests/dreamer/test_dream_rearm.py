"""Dream timers survive a deriver restart.

Dream timers are asyncio tasks in the deriver, so a restart cancelled every dream the old
process was waiting to run, and nothing set them again until the peer's next conclusion.
At start the deriver now re-arms them from the database (DreamScheduler.rearm) with the
time each has left.
"""

import asyncio
import datetime
from unittest.mock import patch

import pytest
from nanoid import generate as generate_nanoid
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from src import crud, models
from src.dreamer.dream_scheduler import (
    DreamScheduler,
    check_and_schedule_dream,
    set_dream_scheduler,
)
from src.schemas import DreamType
from src.utils.work_unit import construct_work_unit_key


def _now() -> datetime.datetime:
    return datetime.datetime.now(datetime.UTC)


@pytest.fixture(autouse=True)
def _dream_config():  # pyright: ignore[reportUnusedFunction]
    with (
        patch("src.dreamer.dream_scheduler.settings.DREAM.ENABLED", True),
        patch("src.dreamer.dream_scheduler.settings.DREAM.DOCUMENT_THRESHOLD", 50),
        patch("src.dreamer.dream_scheduler.settings.DREAM.ENABLED_TYPES", ["omni"]),
        patch("src.dreamer.dream_scheduler.settings.DREAM.IDLE_TIMEOUT_MINUTES", 60),
        patch("src.dreamer.dream_scheduler.settings.DREAM.MIN_HOURS_BETWEEN_DREAMS", 8),
        patch("src.dreamer.dream_scheduler.settings.DERIVER.SCHEDULER", "deriver"),
    ):
        DreamScheduler.reset_singleton()
        yield
        DreamScheduler.reset_singleton()


async def _pair_with_conclusions(
    db: AsyncSession,
    sample_data: tuple[models.Workspace, models.Peer],
    *,
    newest_age: datetime.timedelta,
) -> models.Collection:
    """A collection over the dream threshold (60 explicit conclusions) whose newest
    conclusion is ``newest_age`` old."""
    workspace, peer = sample_data
    collection = models.Collection(
        observer=peer.name, observed=peer.name, workspace_name=workspace.name
    )
    db.add(collection)
    session = models.Session(
        name=f"s-{generate_nanoid()}", workspace_name=workspace.name
    )
    db.add(session)
    await db.commit()
    created_at = _now() - newest_age
    docs = [
        models.Document(
            content="synthetic conclusion",
            level="explicit",
            workspace_name=workspace.name,
            observer=peer.name,
            observed=peer.name,
            session_name=session.name,
            created_at=created_at,
        )
        for _ in range(60)
    ]
    db.add_all(docs)
    await crud.record_explicit_documents(db, docs)
    await db.commit()
    await db.refresh(collection)
    return collection


def _dream_key(collection: models.Collection) -> str:
    return construct_work_unit_key(
        collection.workspace_name,
        {
            "task_type": "dream",
            "observer": collection.observer,
            "observed": collection.observed,
            "dream_type": DreamType.OMNI.value,
        },
    )


async def _dream_items(db: AsyncSession, collection: models.Collection) -> int:
    rows = (
        await db.execute(
            select(models.QueueItem.id).where(
                models.QueueItem.task_type == "dream",
                models.QueueItem.work_unit_key == _dream_key(collection),
            )
        )
    ).all()
    await db.commit()
    return len(rows)


@pytest.mark.asyncio
async def test_a_dream_timer_survives_a_deriver_restart(
    db_session: AsyncSession, sample_data: tuple[models.Workspace, models.Peer]
):
    # The old process: the peer's last conclusion came 59 min 57 s ago, and a timer waits.
    collection = await _pair_with_conclusions(
        db_session, sample_data, newest_age=datetime.timedelta(minutes=59, seconds=57)
    )
    old = DreamScheduler()
    set_dream_scheduler(old)
    assert await check_and_schedule_dream(db_session, collection)
    assert _dream_key(collection) in old.pending_dreams

    # Restart: the old process stops and its timers go with it.
    await old.shutdown()
    DreamScheduler.reset_singleton()
    assert await _dream_items(db_session, collection) == 0

    # The new process re-arms at start; the dream runs when the 60 idle minutes are up.
    new = DreamScheduler()
    set_dream_scheduler(new)
    assert await new.rearm() == 1
    for _ in range(100):
        if await _dream_items(db_session, collection):
            break
        await asyncio.sleep(0.1)
    assert await _dream_items(db_session, collection) == 1
    await new.shutdown()


@pytest.mark.asyncio
async def test_rearm_waits_for_the_idle_time_left(
    db_session: AsyncSession, sample_data: tuple[models.Workspace, models.Peer]
):
    collection = await _pair_with_conclusions(
        db_session, sample_data, newest_age=datetime.timedelta(minutes=20)
    )
    scheduler = DreamScheduler()
    with patch.object(
        scheduler, "schedule_dream", wraps=scheduler.schedule_dream
    ) as spy:
        assert await scheduler.rearm() == 1
    delay = spy.call_args.args[2]
    assert 39.9 < delay < 40.1  # 60 idle minutes less the 20 already passed
    assert await _dream_items(db_session, collection) == 0
    await scheduler.shutdown()


@pytest.mark.asyncio
async def test_rearm_sets_nothing_for_a_dream_already_queued(
    db_session: AsyncSession, sample_data: tuple[models.Workspace, models.Peer]
):
    collection = await _pair_with_conclusions(
        db_session, sample_data, newest_age=datetime.timedelta(minutes=90)
    )
    db_session.add(
        models.QueueItem(
            work_unit_key=_dream_key(collection),
            payload={"task_type": "dream"},
            task_type="dream",
            workspace_name=collection.workspace_name,
            processed=False,
        )
    )
    await db_session.commit()
    scheduler = DreamScheduler()
    assert await scheduler.rearm() == 0
    assert scheduler.pending_dreams == {}


@pytest.mark.asyncio
async def test_rearm_does_nothing_under_the_api_scheduler(
    db_session: AsyncSession, sample_data: tuple[models.Workspace, models.Peer]
):
    await _pair_with_conclusions(
        db_session, sample_data, newest_age=datetime.timedelta(minutes=90)
    )
    scheduler = DreamScheduler()
    with patch("src.dreamer.dream_scheduler.settings.DERIVER.SCHEDULER", "api"):
        assert await scheduler.rearm() == 0
