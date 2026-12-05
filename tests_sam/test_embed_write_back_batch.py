"""The embedding write-back is one executemany keyed by (tenant_id, id).

Per-row UPDATEs left the API's transaction idle between statements while the event
loop was busy (the idle-in-transaction connections under load), and an id-only key
cannot seek the (tenant_id, id) primary key of the hash-partitioned table.
"""

from typing import Any

import pytest
from sqlalchemy.dialects import postgresql

from src.reconciler import embed_now as en


class _Db:
    def __init__(self) -> None:
        self.calls: list[tuple[Any, Any]] = []

    async def execute(self, stmt: Any, params: Any = None, *_a: Any, **_k: Any) -> Any:
        self.calls.append((stmt, params))


def _chunk(i: int) -> Any:
    return en._ClaimedChunk(
        id=i, message_id=f"m{i}", content="x", tenant_id="t1", workspace_name="ws1",
        **{k: "s" for k in en._ClaimedChunk.__dataclass_fields__ if k not in
           ("id", "message_id", "content", "tenant_id", "workspace_name")},
    )


@pytest.mark.asyncio
async def test_write_back_is_one_statement_keyed_by_tenant_and_id():
    db = _Db()
    chunks = [_chunk(i) for i in range(5)]
    await en._persist_pgvector(db, chunks, {i: [0.0] * 3 for i in range(5)})
    assert len(db.calls) == 1
    stmt, params = db.calls[0]
    assert [p["b_id"] for p in params] == list(range(5))
    assert all(p["b_tenant"] == "t1" for p in params)
    sql = str(stmt.compile(dialect=postgresql.dialect()))
    assert "message_embeddings.tenant_id = %(b_tenant)s" in sql
    assert "message_embeddings.id = %(b_id)s" in sql
    assert "sync_state" in sql


@pytest.mark.asyncio
async def test_write_back_of_nothing_runs_nothing():
    db = _Db()
    await en._persist_pgvector(db, [], {})
    assert db.calls == []
