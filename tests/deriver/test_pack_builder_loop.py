"""The deriver's pack builder loop (QueueManager._maybe_pack_build): off by default, paced at
TEMPORAL_VECTOR_PACK_BUILDS_PER_HOUR, slower when idle, and the rollback drop."""

import asyncio

import pytest

from src.config import settings
from src.crud import vector_pack
from src.deriver.queue_manager import QueueManager


def _settings(
    monkeypatch: pytest.MonkeyPatch, pack: bool, per_hour: int, drop: bool = False
) -> None:
    monkeypatch.setattr(settings.TEMPORAL, "VECTOR_PACK", pack)
    monkeypatch.setattr(settings.TEMPORAL, "VECTOR_PACK_BUILDS_PER_HOUR", per_hour)
    monkeypatch.setattr(settings.TEMPORAL, "VECTOR_PACK_DROP", drop)


def _fakes(monkeypatch: pytest.MonkeyPatch, result: int) -> dict[str, int]:
    calls = {"build": 0, "coverage": 0, "drop": 0}

    async def build_next() -> int:
        calls["build"] += 1
        return result

    async def coverage() -> dict[str, int]:
        calls["coverage"] += 1
        return {"members": 1, "missing": 1, "parent": 0, "stale": 0}

    async def drop_all() -> bool:
        calls["drop"] += 1
        return True

    monkeypatch.setattr(vector_pack, "build_next", build_next)
    monkeypatch.setattr(vector_pack, "coverage", coverage)
    monkeypatch.setattr(vector_pack, "drop_all", drop_all)
    return calls


async def _run(qm: QueueManager, seconds: float) -> None:
    qm._maybe_pack_build()  # pyright: ignore[reportPrivateUsage]
    await asyncio.sleep(seconds)
    qm.shutdown_event.set()
    if qm._pack_build_task is not None:  # pyright: ignore[reportPrivateUsage]
        await asyncio.wait_for(qm._pack_build_task, 2)  # pyright: ignore[reportPrivateUsage]


@pytest.mark.asyncio
@pytest.mark.parametrize(("pack", "per_hour"), [(False, 600), (True, 0)])
async def test_off_by_default_settings(
    monkeypatch: pytest.MonkeyPatch, pack: bool, per_hour: int
):
    _settings(monkeypatch, pack, per_hour)
    calls = _fakes(monkeypatch, 1)
    qm = QueueManager()
    await _run(qm, 0.1)
    assert qm._pack_build_task is None  # pyright: ignore[reportPrivateUsage]
    assert calls == {"build": 0, "coverage": 0, "drop": 0}


@pytest.mark.asyncio
async def test_paced_at_the_rate(monkeypatch: pytest.MonkeyPatch):
    _settings(monkeypatch, True, 36_000)  # one member per 0.1 s
    calls = _fakes(monkeypatch, 2)
    qm = QueueManager()
    await _run(qm, 0.45)
    assert 3 <= calls["build"] <= 6
    assert calls["coverage"] == 1  # every 10 minutes
    qm2 = QueueManager()
    qm2._maybe_pack_build()  # pyright: ignore[reportPrivateUsage]
    qm2._maybe_pack_build()  # a second call keeps the one task
    task = qm2._pack_build_task  # pyright: ignore[reportPrivateUsage]
    qm2._maybe_pack_build()  # pyright: ignore[reportPrivateUsage]
    assert qm2._pack_build_task is task  # pyright: ignore[reportPrivateUsage]
    qm2.shutdown_event.set()
    assert task is not None
    await asyncio.wait_for(task, 2)


@pytest.mark.asyncio
async def test_idle_waits_longer(monkeypatch: pytest.MonkeyPatch):
    _settings(monkeypatch, True, 36_000)
    calls = _fakes(monkeypatch, 0)  # nothing to build
    await _run(QueueManager(), 0.45)
    assert calls["build"] == 1


@pytest.mark.asyncio
async def test_drop_runs_only_with_the_switch_off(monkeypatch: pytest.MonkeyPatch):
    _settings(monkeypatch, False, 600, drop=True)
    calls = _fakes(monkeypatch, 1)
    await _run(QueueManager(), 0.1)
    assert calls == {"build": 0, "coverage": 0, "drop": 1}
    _settings(monkeypatch, True, 36_000, drop=True)
    calls = _fakes(monkeypatch, 1)
    await _run(QueueManager(), 0.15)
    assert calls["drop"] == 0
    assert calls["build"] >= 1
