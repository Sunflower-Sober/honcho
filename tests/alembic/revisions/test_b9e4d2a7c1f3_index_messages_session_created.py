"""Hooks for revision b9e4d2a7c1f3 (index each session's live messages by created_at)."""

from __future__ import annotations

from tests.alembic.registry import register_after_upgrade, register_before_upgrade
from tests.alembic.verifier import MigrationVerifier

_INDEX = [("messages", "ix_messages_session_created")]


@register_before_upgrade("b9e4d2a7c1f3")
def prepare_index_messages_session_created(verifier: MigrationVerifier) -> None:
    verifier.assert_indexes_not_exist(_INDEX)


@register_after_upgrade("b9e4d2a7c1f3")
def verify_index_messages_session_created(verifier: MigrationVerifier) -> None:
    verifier.assert_indexes_exist(_INDEX)
