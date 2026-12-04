"""documents: partial index on pending conclusions for the temporal sweep

sam-temporal fork. The deriver's sweep (src/crud/temporal_facts.py sweep_pending) looks every
few minutes for collections whose conclusions still wait for the temporal step
(recorded_at IS NULL). Those rows are few next to the table, so a partial index keeps the
lookup off a scan of every document.

Revision ID: d5e1a7c3b9f2
Revises: c3a7e1f9d2b4
Create Date: 2026-12-04
"""

from collections.abc import Sequence

from migrations.utils import create_index_online, drop_index_online

revision: str = "d5e1a7c3b9f2"
down_revision: str | None = "c3a7e1f9d2b4"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

NAME = "ix_documents_temporal_pending"


def upgrade() -> None:
    create_index_online(
        NAME,
        "documents",
        "tenant_id, workspace_name, observer, observed, created_at",
        where="recorded_at IS NULL AND deleted_at IS NULL",
    )


def downgrade() -> None:
    drop_index_online(NAME, "documents")
