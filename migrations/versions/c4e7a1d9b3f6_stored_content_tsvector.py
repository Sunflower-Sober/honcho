"""store each message's and conclusion's full-text vector

Recall (src/crud/hybrid_context.py) ranks a person's facts and messages by BM25 over
Postgres full text. It computed ``to_tsvector('english', content)`` for every one of
the person's rows on every recall: once for the match, once for the corpus
statistics, and the workspace-wide expression index could not help, because one
workspace holds every member. This stores the vector in ``content_tsv``, so a recall
reads it instead of parsing the text again.

Online, no table rewrite, a few catalog changes only:
1. ADD COLUMN content_tsv tsvector (nullable, no default).
2. A BEFORE INSERT OR UPDATE OF content trigger fills it on every write, from any
   code version, so rows written during and after the deploy are covered.

Older rows stay NULL until ``scripts/backfill_content_tsv.py`` fills them. It is not part of this
revision. Recall reads ``coalesce(content_tsv, to_tsvector('english', content))``, so its results
are the same before, during and after the backfill; it is only faster for filled rows.

Downgrade drops the trigger, the function and the columns.

Revision ID: c4e7a1d9b3f6
Revises: b9e4d2a7c1f3
Create Date: 2026-12-08
"""

from collections.abc import Sequence

from alembic import op

from migrations.utils import column_exists, get_schema

revision: str = "c4e7a1d9b3f6"
down_revision: str | None = "b9e4d2a7c1f3"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

TABLES = ("messages", "documents")
COLUMN = "content_tsv"
FUNCTION = "set_content_tsv"


def _trigger(table: str) -> str:
    return f"trg_{table}_content_tsv"


def upgrade() -> None:
    schema = get_schema()
    op.execute(
        f"""
        CREATE OR REPLACE FUNCTION "{schema}".{FUNCTION}() RETURNS trigger
        LANGUAGE plpgsql AS $$
        BEGIN
            NEW.content_tsv := to_tsvector('english', NEW.content);
            RETURN NEW;
        END
        $$
        """
    )
    for table in TABLES:
        if not column_exists(table, COLUMN):
            op.execute(f'ALTER TABLE "{schema}"."{table}" ADD COLUMN {COLUMN} tsvector')
        op.execute(f'DROP TRIGGER IF EXISTS {_trigger(table)} ON "{schema}"."{table}"')
        op.execute(
            f"CREATE TRIGGER {_trigger(table)} BEFORE INSERT OR UPDATE OF content"
            + f' ON "{schema}"."{table}" FOR EACH ROW EXECUTE FUNCTION'
            + f' "{schema}".{FUNCTION}()'
        )


def downgrade() -> None:
    schema = get_schema()
    for table in TABLES:
        op.execute(f'DROP TRIGGER IF EXISTS {_trigger(table)} ON "{schema}"."{table}"')
        op.execute(f'ALTER TABLE "{schema}"."{table}" DROP COLUMN IF EXISTS {COLUMN}')
    op.execute(f'DROP FUNCTION IF EXISTS "{schema}".{FUNCTION}()')
