"""Recall's message-vector read filters the embeddings to the peer.

With only the join condition on the embeddings side, Postgres read every message embedding in the
database (a seq scan, then a hash join). Filtered to the peer's workspace and author it reads only
that person's rows.
"""

import datetime as dt
from typing import Any

import pytest
from sqlalchemy.dialects import postgresql

from src.crud import hybrid_context as hc


class _Db:
    def __init__(self) -> None:
        self.statements: list[Any] = []

    async def execute(self, stmt: Any, *_a: Any, **_k: Any) -> Any:
        self.statements.append(stmt)

        class _R:
            def all(self) -> list[Any]:
                return []

        return _R()


@pytest.mark.asyncio
async def test_message_vector_read_is_scoped_to_the_peer():
    db = _Db()
    now = dt.datetime.now(dt.UTC)
    await hc._message_candidates(db, "ws1", "user", [0.0] * 1536, now, None, [], {})
    sql = str(
        db.statements[0].compile(
            dialect=postgresql.dialect(), compile_kwargs={"literal_binds": True}
        )
    )
    assert "message_embeddings.workspace_name = 'ws1'" in sql
    assert "message_embeddings.peer_name = 'user'" in sql
    assert "message_embeddings.tenant_id = 'default'" in sql
