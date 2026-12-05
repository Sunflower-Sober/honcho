"""drop the HNSW index on message_embeddings.embedding

Every message embedding written back by the API inserted into this index. No read uses it: the
hybrid recall reads exact distances (`+ 0`), and the generic message search and the dreamer's
search_messages filter on one workspace, where the planner takes the workspace index and an exact
sort with or without this index (same plan either way). Downgrade builds it again (online, per
partition).

Revision ID: f3a7c1e9d2b4
Revises: a7d3c9e1f5b2
Create Date: 2026-12-05
"""

from collections.abc import Sequence

from migrations.utils import create_index_online, drop_index_online

revision: str = "f3a7c1e9d2b4"
down_revision: str | None = "a7d3c9e1f5b2"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    drop_index_online("ix_message_embeddings_embedding_hnsw", "message_embeddings")


def downgrade() -> None:
    create_index_online(
        "ix_message_embeddings_embedding_hnsw",
        "message_embeddings",
        "embedding vector_cosine_ops",
        using="hnsw",
        with_="m = 16, ef_construction = 64",
    )
