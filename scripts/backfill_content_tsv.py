"""Fill content_tsv (revision c4e7a1d9b3f6) on the rows written before the trigger.

    DB=postgresql://user:pass@host:port/db python scripts/backfill_content_tsv.py [--batch 2000] [--pause 0.2]

Recall reads coalesce(content_tsv, to_tsvector('english', content)), so it is correct
before, during and after this run; filled rows are faster. Safe to stop and rerun: it
fills only NULL rows. Each batch is one statement, so one short transaction: BATCH rows
of one partition in (tenant_id, id) order, locked in that order (the documents locking
rule), then the next batch from the last key. ``--pause`` seconds between batches keep
it gentle on a live database; every update is a new row version in every index of the
table. Prints counts and times only.

"""

from __future__ import annotations

import argparse
import os
import time

import psycopg

TABLES = ("messages", "documents")

SQL = """
WITH batch AS (
    SELECT tenant_id, id, content_tsv IS NULL AS todo FROM {part}
    WHERE (tenant_id, id) > (%(t)s, %(i)s)
    ORDER BY tenant_id, id LIMIT %(n)s FOR UPDATE
), upd AS (
    UPDATE {part} p SET content_tsv = to_tsvector('english', p.content)
    FROM batch b WHERE b.todo AND p.tenant_id = b.tenant_id AND p.id = b.id
    RETURNING 1
)
SELECT (SELECT count(*) FROM batch), (SELECT count(*) FROM upd), last.tenant_id, last.id
FROM (SELECT 1) one LEFT JOIN LATERAL (
    SELECT tenant_id, id FROM batch ORDER BY tenant_id DESC, id DESC LIMIT 1
) last ON true
"""


def partitions(conn: psycopg.Connection, schema: str, table: str) -> list[str]:
    rows = conn.execute(
        "SELECT c.relname FROM pg_inherits h JOIN pg_class c ON c.oid = h.inhrelid"
        " WHERE h.inhparent = to_regclass(%s) ORDER BY c.relname",
        (f'"{schema}"."{table}"',),
    ).fetchall()
    return [r[0] for r in rows] or [table]


def fill(conn: psycopg.Connection, schema: str, table: str, batch: int, pause: float) -> int:
    total = 0
    started = time.monotonic()
    for part in partitions(conn, schema, table):
        sql = SQL.format(part=f'"{schema}"."{part}"')
        # '' sorts before every tenant; the id comparison is never reached for it
        t, i = "", (-1 if table == "messages" else "")
        while True:
            seen, filled, t_last, i_last = conn.execute(sql, {"t": t, "i": i, "n": batch}).fetchone()  # pyright: ignore
            total += filled
            if seen < batch:
                break
            t, i = t_last, i_last
            if pause:
                time.sleep(pause)
    print(f"{table}: filled {total} rows in {time.monotonic() - started:.0f} s")
    return total


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=2000)
    ap.add_argument("--pause", type=float, default=0.0)
    ap.add_argument("--schema", default=os.environ.get("DB_SCHEMA", "public"))
    args = ap.parse_args()
    with psycopg.connect(os.environ["DB"], autocommit=True) as conn:
        for table in TABLES:
            fill(conn, args.schema, table, args.batch, args.pause)
            left = conn.execute(f'SELECT count(*) FROM "{args.schema}"."{table}" WHERE content_tsv IS NULL').fetchone()
            print(f"{table}: {left[0] if left else '?'} rows still NULL")


if __name__ == "__main__":
    main()
