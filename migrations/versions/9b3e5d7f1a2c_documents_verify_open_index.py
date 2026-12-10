"""documents: partial index on facts waiting for the verify check

The deriver's grouped verify check and its sweep (src/deriver/verify.py) look for a collection's
facts marked "pending" or "checking" in internal_metadata. Those rows are few next to the table, so
a partial index keeps the lookup off a scan of every document.

Revision ID: 9b3e5d7f1a2c
Revises: d8f2b6a4c1e7
Create Date: 2026-12-08
"""

from collections.abc import Sequence

from migrations.utils import create_index_online, drop_index_online

revision: str = "9b3e5d7f1a2c"
down_revision: str | None = "d8f2b6a4c1e7"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

NAME = "ix_documents_verify_open"


def upgrade() -> None:
    create_index_online(
        NAME,
        "documents",
        "tenant_id, workspace_name, observer, observed, created_at",
        where="(internal_metadata ->> 'verify') IN ('pending', 'checking') AND deleted_at IS NULL",
    )


def downgrade() -> None:
    drop_index_online(NAME, "documents")
