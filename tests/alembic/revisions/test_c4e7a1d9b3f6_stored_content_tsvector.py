"""Hooks for revision c4e7a1d9b3f6 (stored content_tsv on messages and documents)."""

from __future__ import annotations

from sqlalchemy import text

from tests.alembic.registry import register_after_upgrade, register_before_upgrade
from tests.alembic.verifier import MigrationVerifier

_TABLES = ("messages", "documents")


@register_before_upgrade("c4e7a1d9b3f6")
def prepare_stored_content_tsvector(verifier: MigrationVerifier) -> None:
    for table in _TABLES:
        verifier.assert_column_exists(table, "content_tsv", exists=False)


@register_after_upgrade("c4e7a1d9b3f6")
def verify_stored_content_tsvector(verifier: MigrationVerifier) -> None:
    for table in _TABLES:
        verifier.assert_column_exists(table, "content_tsv", exists=True, nullable=True)
        enabled = verifier.conn.execute(
            text(
                "SELECT tgenabled FROM pg_trigger WHERE tgname = :name"
                + " AND tgrelid = to_regclass(:table)"
            ),
            {"name": f"trg_{table}_content_tsv", "table": f'"{verifier.schema}"."{table}"'},
        ).scalar()
        assert enabled == "O", f"trigger on {table}: {enabled!r}"
