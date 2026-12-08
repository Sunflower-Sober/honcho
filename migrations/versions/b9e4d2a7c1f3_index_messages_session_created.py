"""index each session's live messages by created_at

Recall's recent-window cutoff (src/crud/hybrid_context.py::_recent_cutoff) needs the 15th newest
message in the peer's sessions. Ordered over the workspace, Postgres walked the global
ix_messages_created_at index backwards and filtered by workspace afterwards.

The build is CONCURRENTLY (per partition where messages is partitioned), so writes are not blocked.
To build it ahead of a release, run the same CREATE INDEX CONCURRENTLY by hand under the same name;
this revision then finds it valid and does nothing.

Revision ID: b9e4d2a7c1f3
Revises: f3a7c1e9d2b4
Create Date: 2026-12-06
"""

from collections.abc import Sequence

from migrations.utils import create_index_online, drop_index_online

revision: str = "b9e4d2a7c1f3"
down_revision: str | None = "f3a7c1e9d2b4"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

INDEX = "ix_messages_session_created"
TABLE = "messages"


def upgrade() -> None:
    create_index_online(
        INDEX,
        TABLE,
        "tenant_id, workspace_name, session_name, created_at",
        where="deleted_at IS NULL",
    )


def downgrade() -> None:
    drop_index_online(INDEX, TABLE)
