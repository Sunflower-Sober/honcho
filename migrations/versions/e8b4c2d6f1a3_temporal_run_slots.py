"""temporal_run_slots: the cap on supersede runs working at once across the deriver

sam-temporal fork. Supersede runs compete with recall for Postgres. A run takes one of
TEMPORAL_MAX_CONCURRENT_RUNS slots (src/crud/temporal_facts.py take_slot): a row holding a
token and an expiry, set by a compare-and-set update, so no connection is held while the run
waits on the LLM. Rows are created on first use.

Revision ID: e8b4c2d6f1a3
Revises: d5e1a7c3b9f2
Create Date: 2026-12-04
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

from migrations.utils import get_schema

revision: str = "e8b4c2d6f1a3"
down_revision: str | None = "d5e1a7c3b9f2"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

schema = get_schema()


def upgrade() -> None:
    op.create_table(
        "temporal_run_slots",
        sa.Column("slot", sa.Integer(), primary_key=True),
        sa.Column("token", sa.TEXT(), nullable=True),
        sa.Column("until", sa.Float(), nullable=False, server_default=sa.text("0")),
        schema=schema,
    )


def downgrade() -> None:
    op.drop_table("temporal_run_slots", schema=schema)
