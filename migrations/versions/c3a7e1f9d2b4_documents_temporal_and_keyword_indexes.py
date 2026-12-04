"""documents: temporal columns (valid_from, valid_to, recorded_at, superseded_by) and
keyword indexes

sam-temporal fork. A conclusion gets an event-time interval: valid_from (when it became
true), valid_to (when a later conclusion contradicted it; NULL = current), recorded_at
(when the peer said it, the cited message's time) and superseded_by (the conclusion that
closed it). All four are nullable and written only by the fork's deriver; upstream code
ignores them, so the previous release runs on this schema unchanged.

Keyword search over conclusions needs the same two GIN indexes messages already have
(d4b8e2f7a913): full text on to_tsvector('english', content) and trigram on content,
both led by tenant_id and workspace_name (btree_gin). Where btree_gin or pg_trgm is
missing the index is skipped and keyword search falls back to a sequential scan of the
peer's own rows.

Revision ID: c3a7e1f9d2b4
Revises: b7c1d9e4a2f6
Create Date: 2026-12-02
"""

import logging
from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy import text

from migrations.utils import (
    column_exists,
    create_index_online,
    drop_index_online,
    get_schema,
)

revision: str = "c3a7e1f9d2b4"
down_revision: str | None = "b7c1d9e4a2f6"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

schema = get_schema()
logger = logging.getLogger("alembic")
TABLE = "documents"

COLUMNS: list[tuple[str, sa.types.TypeEngine]] = [
    ("valid_from", sa.DateTime(timezone=True)),
    ("valid_to", sa.DateTime(timezone=True)),
    ("recorded_at", sa.DateTime(timezone=True)),
    ("superseded_by", sa.TEXT()),
]

INDEXES: list[tuple[str, str, str | None]] = [
    (
        "ix_documents_tenant_content_fts",
        "tenant_id, workspace_name, to_tsvector('english', content)",
        None,
    ),
    (
        "ix_documents_tenant_content_trgm",
        "tenant_id, workspace_name, content gin_trgm_ops",
        "pg_trgm",
    ),
]


def _extension_installed(extension: str) -> bool:
    return bool(
        op.get_bind().scalar(
            text("SELECT 1 FROM pg_extension WHERE extname = :name"),
            {"name": extension},
        )
    )


def upgrade() -> None:
    for name, type_ in COLUMNS:
        if not column_exists(TABLE, name):
            op.add_column(TABLE, sa.Column(name, type_, nullable=True), schema=schema)
    if not _extension_installed("btree_gin"):
        logger.warning("btree_gin is not installed; skipping the documents keyword indexes")
        return
    for name, columns, extension in INDEXES:
        if extension and not _extension_installed(extension):
            logger.warning("%s is not installed; skipping %s", extension, name)
            continue
        create_index_online(name, TABLE, columns, using="gin")


def downgrade() -> None:
    for name, _, _ in reversed(INDEXES):
        drop_index_online(name, TABLE)
    for name, _ in reversed(COLUMNS):
        if column_exists(TABLE, name):
            op.drop_column(TABLE, name, schema=schema)
