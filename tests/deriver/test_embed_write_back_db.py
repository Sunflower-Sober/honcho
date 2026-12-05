"""The batched embedding write-back against Postgres.

_persist_pgvector writes every claimed row in one executemany keyed by
(tenant_id, id). Checked here on the test database: the vectors land exactly
(pgvector bind through executemany), every row flips to synced, a row already
synced is left alone, and a key with another tenant does not touch the row.
"""

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from src import models
from src.reconciler import embed_now as en
from tests.deriver.test_embed_now import _create_message_with_pending_chunks

DIM = 1536


def _vec(seed: int) -> list[float]:
    return [((seed * 31 + i) % 97) / 97.0 for i in range(DIM)]


def _claimed(row_id: int, message_id: str, tenant: str, ws: str) -> en._ClaimedChunk:
    return en._ClaimedChunk(
        id=row_id, message_id=message_id, content="x", tenant_id=tenant,
        workspace_name=ws, session_name=None, peer_name=None,
    )


async def _row(db: AsyncSession, row_id: int) -> models.MessageEmbedding:
    row = await db.get(models.MessageEmbedding, (models.DEFAULT_TENANT_ID, row_id))
    assert row is not None
    await db.refresh(row)
    return row


@pytest.mark.asyncio
async def test_batched_write_back_stores_each_vector(
    db_session: AsyncSession, sample_data: tuple[models.Workspace, models.Peer]
) -> None:
    workspace, peer = sample_data
    message_id, ids = await _create_message_with_pending_chunks(
        db_session, workspace, peer, ["one", "two", "three"]
    )
    claimed = [_claimed(i, message_id, models.DEFAULT_TENANT_ID, workspace.name) for i in ids]
    vectors = {i: _vec(n) for n, i in enumerate(ids)}
    await en._persist_pgvector(db_session, claimed, vectors)
    await db_session.commit()
    for i in ids:
        row = await _row(db_session, i)
        assert row.sync_state == "synced"
        assert row.sync_attempts == 0
        assert [round(float(x), 5) for x in row.embedding] == [round(x, 5) for x in vectors[i]]


@pytest.mark.asyncio
async def test_batched_write_back_keeps_synced_rows_and_other_tenants_keys(
    db_session: AsyncSession, sample_data: tuple[models.Workspace, models.Peer]
) -> None:
    workspace, peer = sample_data
    message_id, ids = await _create_message_with_pending_chunks(
        db_session, workspace, peer, ["a", "b"]
    )
    done, other = ids
    await en._persist_pgvector(
        db_session, [_claimed(done, message_id, models.DEFAULT_TENANT_ID, workspace.name)],
        {done: _vec(1)},
    )
    await db_session.commit()
    # Second write: the synced row must keep its first vector (sync_state guard), and a
    # key naming another tenant must not touch this tenant's row with the same id.
    await en._persist_pgvector(
        db_session,
        [
            _claimed(done, message_id, models.DEFAULT_TENANT_ID, workspace.name),
            _claimed(other, message_id, "some-other-tenant", workspace.name),
        ],
        {done: _vec(2), other: _vec(3)},
    )
    await db_session.commit()
    first = await _row(db_session, done)
    assert [round(float(x), 5) for x in first.embedding] == [round(x, 5) for x in _vec(1)]
    untouched = await _row(db_session, other)
    assert untouched.sync_state == "pending"
    assert untouched.embedding is None
