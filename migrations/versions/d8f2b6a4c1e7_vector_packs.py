"""member packs for recall: each member's facts and messages in a few rows, plus a change log

Recall (src/crud/hybrid_context.py) read every one of a member's facts and messages, and every
stored vector, on each recall, in random page reads. A pack (src/crud/vector_pack.py) holds what
recall needs of those rows (vectors as int16 at full dimension, the stored tsvector, the text and
the fields recall shows) in segments of a few hundred rows, read as a few sequential values. The
pack is a derived copy, so writes must reach it:

- ``vector_pack_changes``: AFTER triggers on documents, messages, message_embeddings and
  conclusion_source_messages log the id of every row a write touches, with the writer's
  transaction id. A recall re-reads the logged rows newer than its pack (a deleted row is
  dropped at once); the deriver folds them into the pack after each pass.
- ``vector_pack_parent_changes``: a workspace, peer or session tombstoned (or restored)
  hides or shows all its rows; recall then reads the member from the source tables and the
  pack is rebuilt.

The pack's watermark is a snapshot's xmin: every transaction below it had committed when
the pack was read, so a change at or above it is re-read, however long its transaction ran.
The tables start empty: recall reads the source tables until a member's pack exists
(scripts/build_vector_packs.py, or the build a recall starts). Also an index on
message_embeddings by author for the pack build.

Revision ID: d8f2b6a4c1e7
Revises: c4e7a1d9b3f6
Create Date: 2026-12-08
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import ARRAY

from migrations.utils import create_index_online, drop_index_online, get_schema

revision: str = "d8f2b6a4c1e7"
down_revision: str | None = "c4e7a1d9b3f6"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

INDEX = "ix_message_embeddings_peer_created"
LOG = "vector_pack_changes"
PARENT_LOG = "vector_pack_parent_changes"
KEYS = "vector_pack_keys"

# table -> (trigger function body, the columns whose change matters for recall)
_XID = "pg_current_xact_id()::text::bigint"


def _has_pack(schema: str, tenant: str, ws: str, kind: str, observer: str, observed: str) -> str:
    """SQL: the member has (or is building) a pack of this kind. Writes for members with no
    pack are not logged: a pack built later reads them from the source."""
    return (
        f'EXISTS (SELECT 1 FROM "{schema}".{KEYS} k WHERE k.tenant_id = {tenant} AND k.workspace_name = {ws}'
        f" AND k.kind = '{kind}' AND k.observer = {observer} AND k.observed = {observed})"
    )


def _log(schema: str, kind: str, observer: str, observed: str, item: str, src: str) -> str:
    """INSERT of one change row, if the member has a pack; ``src`` is NEW or OLD."""
    has = _has_pack(schema, f"{src}.tenant_id", f"{src}.workspace_name", kind, observer, observed)
    return (
        f'INSERT INTO "{schema}".{LOG} (tenant_id, workspace_name, kind, observer, observed, item_id, xid)'
        f" SELECT {src}.tenant_id, {src}.workspace_name, '{kind}', {observer}, {observed}, {item}, {_XID}"
        f" WHERE {has};"
    )


# The columns whose change matters for recall, per table. They are tested in the function
# body, not with UPDATE OF or WHEN: a column named in a trigger's definition cannot change
# type, and scripts/configure_embeddings.py changes the embedding columns' dimensions.
_COLUMNS = {
    # internal_metadata: its message time and said-unknown mark decide the said time (said_time.py).
    "documents": ["content", "embedding", "deleted_at", "recorded_at", "valid_to", "valid_from", "superseded_by",
                  "session_name", "observer", "observed", "internal_metadata"],
    "messages": ["content", "deleted_at", "created_at", "session_name", "peer_name"],
    "message_embeddings": ["embedding", "message_id", "peer_name"],
    "conclusion_source_messages": ["conclusion_id", "message_id"],
    "sessions": ["deleted_at"],
    "peers": ["deleted_at"],
    "workspaces": ["deleted_at"],
}


def _functions(schema: str) -> dict[str, tuple[str, str]]:
    table = ""

    def both(body_new: str, body_old: str) -> str:
        changed = " OR ".join(f"OLD.{c} IS DISTINCT FROM NEW.{c}" for c in _COLUMNS[table])
        return (
            "BEGIN\n"
            f"  IF TG_OP = 'UPDATE' AND NOT ({changed}) THEN RETURN NULL; END IF;\n"
            f"  IF TG_OP <> 'DELETE' THEN {body_new} END IF;\n"
            f"  IF TG_OP <> 'INSERT' THEN {body_old} END IF;\n"
            "  RETURN NULL;\nEND"
        )

    def doc() -> str:
        return both(
            _log(schema, "fact", "NEW.observer", "NEW.observed", "NEW.id", "NEW"),
            _log(schema, "fact", "OLD.observer", "OLD.observed", "OLD.id", "OLD"),
        )

    # A fact's said time can be the newest message it cites, so a message's change also
    # touches the facts that cite it.
    def citing(src: str) -> str:
        return (
            f' INSERT INTO "{schema}".{LOG} (tenant_id, workspace_name, kind, observer, observed, item_id, xid)'
            f" SELECT d.tenant_id, d.workspace_name, 'fact', d.observer, d.observed, d.id, {_XID}"
            f' FROM "{schema}".conclusion_source_messages c JOIN "{schema}".documents d'
            f" ON d.tenant_id = c.tenant_id AND d.id = c.conclusion_id"
            f" WHERE c.tenant_id = {src}.tenant_id AND c.message_id = {src}.public_id"
            f" AND {_has_pack(schema, 'd.tenant_id', 'd.workspace_name', 'fact', 'd.observer', 'd.observed')};"
        )

    def msg() -> str:
        return both(
            _log(schema, "message", "''", "NEW.peer_name", "NEW.public_id", "NEW") + citing("NEW"),
            _log(schema, "message", "''", "OLD.peer_name", "OLD.public_id", "OLD") + citing("OLD"),
        )

    def emb() -> str:
        return both(
            _log(schema, "message", "''", "NEW.peer_name", "NEW.message_id", "NEW"),
            _log(schema, "message", "''", "OLD.peer_name", "OLD.message_id", "OLD"),
        )

    # A citation changes the cited message (its cited_by) and the citing fact (its said time).
    msg_has = _has_pack(schema, "m.tenant_id", "m.workspace_name", "message", "''", "m.peer_name")

    def cite(src: str) -> str:
        return (
            f'INSERT INTO "{schema}".{LOG} (tenant_id, workspace_name, kind, observer, observed, item_id, xid)'
            f" SELECT d.tenant_id, d.workspace_name, 'fact', d.observer, d.observed, d.id, {_XID}"
            f' FROM "{schema}".documents d WHERE d.tenant_id = {src}.tenant_id AND d.id = {src}.conclusion_id'
            f" AND {_has_pack(schema, 'd.tenant_id', 'd.workspace_name', 'fact', 'd.observer', 'd.observed')};"
            f' INSERT INTO "{schema}".{LOG} (tenant_id, workspace_name, kind, observer, observed, item_id, xid)'
            f" SELECT m.tenant_id, m.workspace_name, 'message', '', m.peer_name, m.public_id, {_XID}"
            f' FROM "{schema}".messages m WHERE m.tenant_id = {src}.tenant_id AND m.public_id = {src}.message_id'
            f" AND {msg_has};"
        )

    def csm() -> str:
        return both(cite("NEW"), cite("OLD"))

    def parent(kind: str, name: str) -> str:
        ws = "name" if kind == "workspace" else "workspace_name"
        return both(
            f'INSERT INTO "{schema}".{PARENT_LOG} (tenant_id, workspace_name, kind, name, xid)'
            f" VALUES (NEW.tenant_id, NEW.{ws}, '{kind}', NEW.{name}, {_XID});",
            f'INSERT INTO "{schema}".{PARENT_LOG} (tenant_id, workspace_name, kind, name, xid)'
            f" VALUES (OLD.tenant_id, OLD.{ws}, '{kind}', OLD.{name}, {_XID});",
        )

    makers = {
        "documents": doc,
        "messages": msg,
        "message_embeddings": emb,
        "conclusion_source_messages": csm,
        "sessions": lambda: parent("session", "name"),
        "peers": lambda: parent("peer", "name"),
        "workspaces": lambda: parent("workspace", "name"),
    }
    out: dict[str, tuple[str, str]] = {}
    for table in _COLUMNS:  # noqa: B007 (both() reads it)
        # A new workspace, peer or session hides nothing: only their tombstones are logged.
        events = "DELETE OR UPDATE" if table in ("sessions", "peers", "workspaces") else "INSERT OR DELETE OR UPDATE"
        out[table] = (makers[table](), events)
    return out


def _fn(table: str) -> str:
    return f"vector_pack_log_{table}"


def upgrade() -> None:
    schema = get_schema()
    op.create_table(
        "vector_packs",
        sa.Column("tenant_id", sa.TEXT(), nullable=False),
        sa.Column("workspace_name", sa.TEXT(), nullable=False),
        sa.Column("kind", sa.TEXT(), nullable=False),
        sa.Column("observer", sa.TEXT(), nullable=False),
        sa.Column("observed", sa.TEXT(), nullable=False),
        sa.Column("seg", sa.Integer(), nullable=False),
        sa.Column("n", sa.Integer(), nullable=False),
        sa.Column("nv", sa.Integer(), nullable=False),
        sa.Column("dims", sa.Integer(), nullable=False),
        sa.Column("item_ids", ARRAY(sa.TEXT()), nullable=False),
        sa.Column("vec_ids", ARRAY(sa.TEXT()), nullable=False),
        sa.Column("vec_rows", sa.LargeBinary(), nullable=False),
        sa.Column("vecs", sa.LargeBinary(), nullable=False),
        sa.Column("scales", sa.LargeBinary(), nullable=False),
        sa.Column("resid", sa.LargeBinary(), nullable=False),
        sa.Column("meta", sa.LargeBinary(), nullable=False),
        sa.Column("wm_xid", sa.BigInteger(), nullable=False),
        sa.Column("version", sa.BigInteger(), nullable=False, server_default=sa.text("0")),
        sa.Column("built_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.PrimaryKeyConstraint(
            "tenant_id", "workspace_name", "kind", "observer", "observed", "seg", name="pk_vector_packs"
        ),
        schema=schema,
    )
    # int16 vectors do not compress: store them out of line without trying. meta (JSON) does.
    op.execute(f'ALTER TABLE "{schema}".vector_packs ALTER COLUMN vecs SET STORAGE EXTERNAL')
    op.create_table(
        LOG,
        sa.Column("id", sa.BigInteger(), sa.Identity(), primary_key=True),
        sa.Column("tenant_id", sa.TEXT(), nullable=False),
        sa.Column("workspace_name", sa.TEXT(), nullable=False),
        sa.Column("kind", sa.TEXT(), nullable=False),
        sa.Column("observer", sa.TEXT(), nullable=False),
        sa.Column("observed", sa.TEXT(), nullable=False),
        sa.Column("item_id", sa.TEXT(), nullable=False),
        sa.Column("xid", sa.BigInteger(), nullable=False),
        sa.Column("changed_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("clock_timestamp()")),
        schema=schema,
    )
    op.create_index(
        "ix_vector_pack_changes_key_xid", LOG,
        ["tenant_id", "workspace_name", "kind", "observer", "observed", "xid"], schema=schema,
    )
    op.create_index("ix_vector_pack_changes_changed_at", LOG, ["changed_at"], schema=schema)
    op.create_table(
        PARENT_LOG,
        sa.Column("id", sa.BigInteger(), sa.Identity(), primary_key=True),
        sa.Column("tenant_id", sa.TEXT(), nullable=False),
        sa.Column("workspace_name", sa.TEXT(), nullable=False),
        sa.Column("kind", sa.TEXT(), nullable=False),
        sa.Column("name", sa.TEXT(), nullable=False),
        sa.Column("xid", sa.BigInteger(), nullable=False),
        sa.Column("changed_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("clock_timestamp()")),
        schema=schema,
    )
    # A member's pack keys: written (and committed) before its first pack is read; the
    # triggers log a write only for a member listed here (scripts and vector_pack.ensure_key).
    op.create_table(
        KEYS,
        sa.Column("tenant_id", sa.TEXT(), nullable=False),
        sa.Column("workspace_name", sa.TEXT(), nullable=False),
        sa.Column("kind", sa.TEXT(), nullable=False),
        sa.Column("observer", sa.TEXT(), nullable=False),
        sa.Column("observed", sa.TEXT(), nullable=False),
        sa.PrimaryKeyConstraint("tenant_id", "workspace_name", "kind", "observer", "observed", name="pk_vector_pack_keys"),
        schema=schema,
    )
    op.create_index(
        "ix_vector_pack_parent_changes_ws_xid", PARENT_LOG, ["tenant_id", "workspace_name", "xid"], schema=schema
    )
    for table, (body, events) in _functions(schema).items():
        op.execute(
            f'CREATE OR REPLACE FUNCTION "{schema}".{_fn(table)}() RETURNS trigger LANGUAGE plpgsql AS $$\n{body}\n$$'
        )
        op.execute(f'DROP TRIGGER IF EXISTS trg_{table}_vector_pack ON "{schema}"."{table}"')
        op.execute(
            f'CREATE TRIGGER trg_{table}_vector_pack AFTER {events} ON "{schema}"."{table}"'
            f' FOR EACH ROW EXECUTE FUNCTION "{schema}".{_fn(table)}()'
        )
    create_index_online(INDEX, "message_embeddings", "tenant_id, workspace_name, peer_name, created_at")


def downgrade() -> None:
    schema = get_schema()
    drop_index_online(INDEX, "message_embeddings")
    for table in _functions(schema):
        op.execute(f'DROP TRIGGER IF EXISTS trg_{table}_vector_pack ON "{schema}"."{table}"')
        op.execute(f'DROP FUNCTION IF EXISTS "{schema}".{_fn(table)}()')
    op.drop_table(KEYS, schema=schema)
    op.drop_table(PARENT_LOG, schema=schema)
    op.drop_table(LOG, schema=schema)
    op.drop_table("vector_packs", schema=schema)
