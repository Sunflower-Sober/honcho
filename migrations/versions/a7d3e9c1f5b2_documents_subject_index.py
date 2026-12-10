"""documents: partial index on current facts' subject keys

Supersede takes a pending fact's same-subject facts as candidates
(TEMPORAL_SUPERSEDE_SUBJECT_CANDIDATES), looked up by the subject key in internal_metadata among a
collection's current facts. Only facts with a key are in the index.

Revision ID: a7d3e9c1f5b2
Revises: 9b3e5d7f1a2c
Create Date: 2026-12-08
"""

from collections.abc import Sequence

from migrations.utils import create_index_online, drop_index_online

revision: str = "a7d3e9c1f5b2"
down_revision: str | None = "9b3e5d7f1a2c"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

NAME = "ix_documents_subject"


def upgrade() -> None:
    create_index_online(
        NAME,
        "documents",
        "tenant_id, workspace_name, observer, observed, (internal_metadata ->> 'subject')",
        where="(internal_metadata ->> 'subject') <> '' AND valid_to IS NULL AND deleted_at IS NULL",
    )


def downgrade() -> None:
    drop_index_online(NAME, "documents")
