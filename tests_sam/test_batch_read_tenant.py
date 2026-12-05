"""The deriver's batch read binds the tenant flag-off too.

Every messages index starts with tenant_id. Without a tenant_id predicate the batch read
(token-window CTE) scans each of those indexes whole, so its cost grows with the whole messages
table. Flag off, the work unit key carries no tenant, so the read must bind the instance tenant
itself.
"""

import re
from contextlib import asynccontextmanager
from typing import Any

import pytest
from sqlalchemy.dialects import postgresql

from src.config import settings
from src.deriver import queue_manager as qm_module


class _Result:
    def __init__(self, scalar: Any = None):
        self._scalar = scalar

    def scalar_one_or_none(self) -> Any:
        return self._scalar

    def all(self) -> list[Any]:
        return []


class _Db:
    def __init__(self) -> None:
        self.statements: list[Any] = []

    async def execute(self, stmt: Any, *_a: Any, **_k: Any) -> _Result:
        self.statements.append(stmt)
        # The first read is the ownership check; say the worker still owns the unit.
        return _Result("aqs" if len(self.statements) == 1 else None)


@pytest.mark.asyncio
async def test_flag_off_batch_read_binds_instance_tenant(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(settings, "MULTI_TENANT", False)
    monkeypatch.setattr(settings, "TENANT_ID", None, raising=False)
    db = _Db()

    @asynccontextmanager
    async def fake_service_db(*_a: Any, **_k: Any):
        yield db

    monkeypatch.setattr(qm_module, "service_db", fake_service_db)
    qm = qm_module.QueueManager()
    await qm.get_queue_item_batch(
        task_type="representation",
        work_unit_key="representation:ws1:s1:user",
        aqs_id="aqs",
    )
    assert len(db.statements) == 2, "expected the ownership check and the batch read"
    sql = str(
        db.statements[1].compile(
            dialect=postgresql.dialect(), compile_kwargs={"literal_binds": True}
        )
    )
    # Every messages alias in the batch read is filtered on the instance tenant.
    aliases = set(re.findall(r"\bmessages(?:_\d+)?\b(?=\.)", sql))
    assert aliases, sql
    for alias in aliases:
        assert f"{alias}.tenant_id = 'default'" in sql, f"{alias} has no tenant_id predicate"
