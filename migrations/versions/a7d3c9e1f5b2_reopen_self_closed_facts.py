"""Reopen facts the supersede step closed by themselves or in a cycle

sam-temporal fork. Before the guard in src/crud/temporal_facts.py, a run could pair a fact
with a pending row it was never a candidate for, because the OLD list is shared by the run:
itself (superseded_by = its own id), or facts of one message closing each other in a cycle
(A closed by B and B by A, or A by B, B by C and C by A). Every fact on it is still true.

This reopens them (valid_to and superseded_by back to NULL) and puts them back into the
supersede step's pending state (recorded_at NULL): while closed they were out of the
candidate pool, so a newer fact that really contradicts one was never judged against it.
The deriver's sweep (sweep_pending) takes pending rows again and the judge sees them; a
newer contradicting fact then closes the reopened one (the step's "candidate said after
the row" rule).

One statement (UPDATE ... RETURNING inside a WITH, counted by the outer SELECT): the deploy
runs this while the old deriver still writes, and separate statements would each see a
different snapshot. Not batched: neither predicate has an index of its own (the self test is
one pass over documents; the cycle walk follows each closed row's closers by primary key, at
most MAX_CYCLE steps, and a real chain ends at its current fact after a step or two), so
batches would rescan documents each time. Idempotent: a second run finds none. That statement
gets a 30-minute statement_timeout instead of env.py's 5 minutes: the recursive walk has not
been measured at production size and may hash-join over full scans; the earlier limit is
restored right after it.

It logs counts only (no ids or text): self-closed rows reopened, rows on two-row cycles and
on longer ones (up to MAX_CYCLE) reopened, the
workspaces they belong to, and, as information, how many self-closes exist after the
statement (the old deriver can still write some until the new one with the guard runs).
The downgrade does nothing.

Revision ID: a7d3c9e1f5b2
Revises: e8b4c2d6f1a3
Create Date: 2026-12-05
"""

import logging
from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

from migrations.utils import get_schema

revision: str = "a7d3c9e1f5b2"
down_revision: str | None = "e8b4c2d6f1a3"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

schema = get_schema()
logger = logging.getLogger("alembic.runtime.migration")

# Longest supersede cycle looked for (A closed by B ... closed by A).
MAX_CYCLE = 10
# Time limit for the one data statement (see upgrade).
STATEMENT_TIMEOUT = "30min"


def upgrade() -> None:
    conn = op.get_bind()
    d = f'"{schema}".documents'
    # The walk is unmeasured at production size and may hash-join over full scans of
    # documents; env.py's 5-minute statement_timeout could abort the deploy. 30 minutes for
    # this statement only: the earlier value is restored right after it, so later revisions
    # in the same transaction keep theirs.
    before_timeout = conn.execute(sa.text("SHOW statement_timeout")).scalar_one()
    conn.execute(sa.text(f"SET LOCAL statement_timeout = '{STATEMENT_TIMEOUT}'"))
    reopened_self, reopened_pair, reopened_longer, workspaces = conn.execute(
        sa.text(
            # Walk each closed row's chain of closers by primary key, at most MAX_CYCLE
            # steps; a row whose walk comes back to it is on a cycle (length = the step).
            "WITH RECURSIVE walk(tenant_id, start, cur, step) AS ("
            f"  SELECT tenant_id, id, superseded_by, 1 FROM {d}"
            "   WHERE superseded_by IS NOT NULL AND superseded_by <> id"
            "  UNION ALL"
            f"  SELECT w.tenant_id, w.start, n.superseded_by, w.step + 1 FROM walk w JOIN {d} n"
            "   ON n.tenant_id = w.tenant_id AND n.id = w.cur"
            "   WHERE n.superseded_by IS NOT NULL AND w.cur <> w.start AND w.step < :max_cycle"
            "), bad AS ("
            f"  SELECT tenant_id, id, 'self' AS kind FROM {d}"
            "   WHERE superseded_by IS NOT NULL AND superseded_by = id"
            "  UNION ALL"
            "  SELECT tenant_id, start, CASE WHEN min(step) = 2 THEN 'pair' ELSE 'longer' END"
            "   FROM walk WHERE cur = start GROUP BY tenant_id, start"
            "), u AS ("
            f"  UPDATE {d} t SET valid_to = NULL, superseded_by = NULL, recorded_at = NULL"
            "   FROM bad WHERE t.tenant_id = bad.tenant_id AND t.id = bad.id"
            "   RETURNING t.tenant_id, t.workspace_name, bad.kind"
            ") SELECT count(*) FILTER (WHERE kind = 'self'), count(*) FILTER (WHERE kind = 'pair'),"
            "  count(*) FILTER (WHERE kind = 'longer'), count(DISTINCT (tenant_id, workspace_name)) FROM u"
        ),
        {"max_cycle": MAX_CYCLE},
    ).one()
    conn.execute(
        sa.text("SELECT set_config('statement_timeout', :v, true)"),
        {"v": before_timeout},
    )
    left = conn.execute(
        sa.text(
            f"SELECT count(*) FROM {d} WHERE superseded_by IS NOT NULL AND superseded_by = id"
        )
    ).scalar_one()
    logger.warning(
        "reopen self-closed facts: self=%d cycle2=%d cycle3to%d=%d workspaces=%d "
        "self_left_after=%d (information)",
        reopened_self,
        reopened_pair,
        MAX_CYCLE,
        reopened_longer,
        workspaces,
        left,
    )


def downgrade() -> None:
    # A self-close or a two-row cycle is never right; nothing to restore.
    pass
