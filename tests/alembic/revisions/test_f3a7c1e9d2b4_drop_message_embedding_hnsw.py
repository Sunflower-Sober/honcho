"""Hooks for revision f3a7c1e9d2b4 (drop the HNSW index on message_embeddings)."""

from __future__ import annotations

from tests.alembic.registry import register_after_upgrade, register_before_upgrade
from tests.alembic.verifier import MigrationVerifier

_INDEX = [("message_embeddings", "ix_message_embeddings_embedding_hnsw")]


@register_before_upgrade("f3a7c1e9d2b4")
def prepare_drop_message_embedding_hnsw(verifier: MigrationVerifier) -> None:
    verifier.assert_indexes_exist(_INDEX)


@register_after_upgrade("f3a7c1e9d2b4")
def verify_drop_message_embedding_hnsw(verifier: MigrationVerifier) -> None:
    verifier.assert_indexes_not_exist(_INDEX)
