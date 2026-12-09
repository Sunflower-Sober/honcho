"""Build (or rebuild) recall's vector packs (src/crud/vector_pack.py) for every member.

    python scripts/build_vector_packs.py [--workspace W] [--concurrency 4] [--append]

One pack per fact collection (observer, observed) and one for the messages of each observed peer. A rebuild
reads all of a member's stored vectors once and drops deleted rows; --append only adds rows
written since each pack's watermark. Safe to run beside live traffic: each pack is written in
its own short transaction under its own advisory lock (a pack being refreshed is skipped).
Prints counts and timings only.
"""

import argparse
import asyncio
import time

from sqlalchemy import distinct, select, text
from sqlalchemy.dialects.postgresql import insert

from src import models
from src.crud import vector_pack as vp
from src.dependencies import tracked_db


async def _targets(workspace: str | None) -> list[tuple[str, str, str, str]]:
    D, E = models.Document, models.MessageEmbedding
    async with tracked_db("vector_pack.backfill.list", read_only=True) as db:
        q = select(distinct(D.workspace_name), D.observer, D.observed).where(
            D.tenant_id == models.scoped_tenant_id(), D.deleted_at.is_(None)
        )
        m = select(distinct(E.workspace_name), E.peer_name).where(E.tenant_id == models.scoped_tenant_id())
        if workspace:
            q, m = q.where(D.workspace_name == workspace), m.where(E.workspace_name == workspace)
        facts = [(vp.FACT, w, o, d) for w, o, d in (await db.execute(q)).all()]
        # Recall reads the messages of the member it recalls (the observed peer of a fact
        # collection); an assistant's own messages are never recalled, so they get no pack.
        observed = {(w, d) for _, w, _, d in facts}
        msgs = [(vp.MESSAGE, w, "", p) for w, p in (await db.execute(m)).all() if (w, p) in observed]
    return facts + msgs


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--append", action="store_true")
    a = ap.parse_args()
    targets = await _targets(a.workspace)
    # All keys first, in one transaction, then one wait (vp.ensure_key): the builds below then
    # find their keys and do not wait one by one behind each other's transactions.
    async with tracked_db("vector_pack.backfill_keys") as db:
        for kind, ws, observer, observed in targets:
            await db.execute(
                insert(models.VectorPackKey)
                .values(tenant_id=models.scoped_tenant_id(), workspace_name=ws, kind=kind,
                        observer=observer, observed=observed)
                .on_conflict_do_nothing()
            )
        await db.commit()
        running = await db.scalar(text(vp._RUNNING_AT_NOW))  # pyright: ignore[reportPrivateUsage]
        await db.commit()
    async with tracked_db("vector_pack.backfill_wait") as db:
        vp.KEY_WAIT_S = 600.0
        if not await vp.wait_for_xids(db, running or []):
            raise SystemExit("a transaction older than the keys ran past 10 minutes; run again")
    sem = asyncio.Semaphore(a.concurrency)
    done = {"packs": 0, "rows": 0, "skipped": 0}
    t0 = time.perf_counter()

    async def one(t: tuple[str, str, str, str]) -> None:
        async with sem, tracked_db("vector_pack.backfill") as db:
            n = await vp.refresh(db, *t, full=not a.append)
            await db.commit()
        if n < 0:
            done["skipped"] += 1
        else:
            done["packs"] += 1
            done["rows"] += n

    await asyncio.gather(*(one(t) for t in targets))
    print(f"targets {len(targets)} packs {done['packs']} rows {done['rows']} skipped {done['skipped']} "
          f"seconds {time.perf_counter() - t0:.1f}")


if __name__ == "__main__":
    asyncio.run(main())
