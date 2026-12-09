"""Member packs for hybrid recall (our fork).

Recall ranks a member's facts and messages by vector, BM25 and trigram similarity, and shows the
best of them. Read from the source tables, that is every row and every stored vector of the member,
each out of line, in random page reads. A pack holds what recall needs of those rows in a few
segment rows (``models.VectorPack``):

- per row: the stored tsvector (as lexeme counts), the text, the times recall filters and
  sorts on, and the fields it shows (``meta``, JSON);
- per vector: int16 at full dimension with one float32 scale, and the norm of its rounding
  error (``resid``).

Recall reads the member's pack while the query embedding is in flight, re-reads the rows
written since the pack was read (``View``), and computes every ranked list in memory. The
vector lists are certified: each pack score has an error bound (rounding plus pgvector's own
float error), and only vectors whose bounds overlap a neighbour's near the cut get their exact
distance from Postgres, so the lists equal the exact scan's (ties by id).

Freshness. Triggers log every write that touches a pack's rows (vector_pack_changes) with the
writer's transaction id; a pack records the xmin of the snapshot it was read under
(``wm_xid``), and every change at or above it is re-read from the source at recall. A deleted
row is therefore gone from a recall as soon as its delete commits. A tombstoned workspace,
peer or session (vector_pack_parent_changes) sends recall to the source tables until the
pack is rebuilt. ``refresh`` folds the changes into the pack; the deriver calls it after
each pass, and its builder (``build_next``) builds missing packs, rebuilds packs a parent
change made unusable and folds changes no pass folded. Recall never writes a pack.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import json
import logging
import secrets
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from sqlalchemy import Text, cast, delete, func, select, text, update
from sqlalchemy.dialects.postgresql import insert

from src import models
from src.config import settings
from src.dependencies import tracked_db

logger = logging.getLogger(__name__)

FACT, MESSAGE = "fact", "message"
SEGMENT_ROWS = 512
# More changed rows than this since the pack was read: recall reads the source tables (and a
# rebuild is started), rather than re-reading them all.
OVERLAY_MAX = 1000
# Error bound added to every score: pgvector sums 1,536 products in float32 (in SIMD lanes)
# and normalises in float8; its distance can differ from the exact one by about 2e-5 for unit
# vectors. 1e-4 is a wide margin.
SQL_FLOAT_MARGIN = 1e-4
EPOCH = dt.datetime(1970, 1, 1, tzinfo=dt.UTC)
_US = dt.timedelta(microseconds=1)
_PG_XMIN = text("SELECT pg_snapshot_xmin(pg_current_snapshot())::text::bigint")

counts = {
    "key_wait_timeout": 0,
    "fact_pack": 0,
    "message_pack": 0,
    "source": 0,
    "cache_hit": 0,
    "cache_miss": 0,
    "ambiguous": 0,
    "overlay_rows": 0,
    "no_pack": 0,
    "parent_change": 0,
    "built_missing": 0,
    "built_parent": 0,
    "built_fold": 0,
}


def us(t: dt.datetime | None) -> int | None:
    if t is None:
        return None
    if t.tzinfo is None:
        t = t.replace(tzinfo=dt.UTC)
    return (t - EPOCH) // _US


def from_us(v: int | None) -> dt.datetime | None:
    return None if v is None else EPOCH + v * _US


def at(v: int) -> dt.datetime:
    return EPOCH + v * _US


def _req(t: dt.datetime | None) -> int:
    v = us(t)
    assert v is not None
    return v


@dataclass
class Row:
    """What recall needs of one fact or message. ``said`` is the fact's said time (messages:
    created_at); ``recorded`` only for facts; ``cited_by`` only for messages."""

    id: str
    said: int | None
    recorded: int | None
    created: int
    session: str | None
    content: str
    tf: dict[str, int]
    valid_to: int | None = None
    superseded_by: str | None = None
    valid_from: int | None = None
    cited_by: tuple[str, ...] = ()
    _padded: str | None = field(default=None, repr=False)
    _prepared: Any = field(default=None, repr=False)

    def meta(self, kind: str) -> list[Any]:
        if kind == FACT:
            return [
                self.said,
                self.recorded,
                self.created,
                self.session,
                self.content,
                self.tf,
                self.valid_to,
                self.superseded_by,
                self.valid_from,
            ]
        return [self.created, self.session, self.content, self.tf, list(self.cited_by)]

    @classmethod
    def from_meta(cls, kind: str, rid: str, m: list[Any]) -> Row:
        if kind == FACT:
            return cls(rid, m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[7], m[8])
        return cls(rid, m[0], None, m[0], m[1], m[2], m[3], cited_by=tuple(m[4]))


# ---------------------------------------------------------------- quantisation and scores


def quantize(vectors: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """int16 rows, their scales and the norm of each row's rounding error, for unit-normalised
    rows: row/|row| = q16 * scale + r, |r| = resid."""
    v = np.asarray(vectors, dtype=np.float64)
    v = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
    scale = np.maximum(np.abs(v).max(axis=1), 1e-12) / 32767.0
    q16 = np.clip(np.rint(v / scale[:, None]), -32767, 32767).astype(np.int16)
    resid = np.linalg.norm(v - q16.astype(np.float64) * scale[:, None], axis=1)
    return q16, scale.astype(np.float32), resid.astype(np.float32)


def _scores(q16: np.ndarray, scale: np.ndarray, q: np.ndarray) -> np.ndarray:
    out = np.empty(len(q16), dtype=np.float64)
    step = 1024
    for i in range(0, len(q16), step):
        out[i : i + step] = np.einsum(
            "ij,j->i", q16[i : i + step].astype(np.float64), q
        )
    return out * scale.astype(np.float64)


# ---------------------------------------------------------------- the pack in memory


@dataclass
class Pack:
    kind: str
    rows: list[Row]
    index: dict[str, int]
    row_seg: np.ndarray  # (n,) segment of each row
    vec_ids: list[str]
    vec_row: np.ndarray  # (nv,) row index of each vector
    q16: np.ndarray  # (nv, dims)
    scale: np.ndarray
    resid: np.ndarray
    wm_xid: int
    built_at: dt.datetime
    sessions: frozenset[str]

    def __len__(self) -> int:
        return len(self.rows)

    def nbytes(self) -> int:
        text_bytes = sum(len(r.content) + 24 * len(r.tf) + 200 for r in self.rows)
        return (
            self.q16.nbytes
            + self.scale.nbytes
            + self.resid.nbytes
            + 8 * len(self.vec_row)
            + text_bytes
        )


def _decode(kind: str, rows: list[Any]) -> Pack:
    """Rows of vector_packs (seg order) -> Pack."""
    all_rows: list[Row] = []
    row_seg: list[int] = []
    vec_ids: list[str] = []
    vec_rows: list[np.ndarray] = []
    q16s, scales, resids = [], [], []
    dims = max((r["dims"] for r in rows), default=0)
    for r in rows:
        base = len(all_rows)
        metas = json.loads(r["meta"]) if r["meta"] else []
        for rid, m in zip(r["item_ids"], metas, strict=True):
            all_rows.append(Row.from_meta(kind, rid, m))
            row_seg.append(r["seg"])
        if r["nv"]:
            vec_ids.extend(r["vec_ids"])
            vec_rows.append(np.frombuffer(r["vec_rows"], dtype=np.int32) + base)
            q16s.append(
                np.frombuffer(r["vecs"], dtype=np.int16).reshape(r["nv"], r["dims"])
            )
            scales.append(np.frombuffer(r["scales"], dtype=np.float32))
            resids.append(np.frombuffer(r["resid"], dtype=np.float32))
    return Pack(
        kind=kind,
        rows=all_rows,
        index={row.id: i for i, row in enumerate(all_rows)},
        row_seg=np.array(row_seg, dtype=np.int32),
        vec_ids=vec_ids,
        vec_row=np.concatenate(vec_rows) if vec_rows else np.zeros(0, np.int32),
        q16=np.concatenate(q16s) if q16s else np.zeros((0, dims), np.int16),
        scale=np.concatenate(scales) if scales else np.zeros(0, np.float32),
        resid=np.concatenate(resids) if resids else np.zeros(0, np.float32),
        wm_xid=rows[0]["wm_xid"],
        built_at=rows[0]["built_at"],
        sessions=frozenset(r.session for r in all_rows if r.session is not None),
    )


_COLS = (
    "seg",
    "n",
    "nv",
    "dims",
    "item_ids",
    "vec_ids",
    "vec_rows",
    "vecs",
    "scales",
    "resid",
    "meta",
    "wm_xid",
    "built_at",
    "version",
)
_FETCH = (
    f"SELECT {', '.join(_COLS)} FROM vector_packs"
    " WHERE tenant_id = %s AND workspace_name = %s AND kind = %s AND observer = %s AND observed = %s"
    " ORDER BY seg"
)


async def _fetch_binary(db: Any, params: tuple[str, ...]) -> list[dict[str, Any]]:
    """The pack's segments in psycopg's binary format (megabytes of bytea: the text format
    sends hex and decodes at about a quarter of the speed)."""
    conn = await db.connection()
    raw = await conn.get_raw_connection()
    async with raw.driver_connection.cursor(binary=True) as cur:
        await cur.execute(_FETCH, params)
        return [dict(zip(_COLS, r, strict=True)) for r in await cur.fetchall()]


# Packs this process read lately: key -> (signature, pack, bytes), least recently used first.
_cache: OrderedDict[tuple[str, ...], tuple[tuple[Any, ...], Pack, int]] = OrderedDict()
_cache_bytes = 0


def _cache_put(key: tuple[str, ...], sig: tuple[Any, ...], pack: Pack) -> None:
    global _cache_bytes
    limit = int(settings.TEMPORAL.VECTOR_PACK_CACHE_MB * 1_000_000)
    old = _cache.pop(key, None)
    if old is not None:
        _cache_bytes -= old[2]
    size = pack.nbytes()
    if size > limit:
        return
    _cache[key] = (sig, pack, size)
    _cache_bytes += size
    while _cache_bytes > limit and _cache:
        _cache_bytes -= _cache.popitem(last=False)[1][2]


def cache_clear() -> None:
    global _cache_bytes
    _cache.clear()
    _cache_bytes = 0


def _key(kind: str, workspace_name: str, observer: str, observed: str) -> list[Any]:
    P = models.VectorPack
    return [
        P.tenant_id == models.scoped_tenant_id(),
        P.workspace_name == workspace_name,
        P.kind == kind,
        P.observer == observer,
        P.observed == observed,
    ]


async def load(
    db: Any, kind: str, workspace_name: str, observer: str, observed: str
) -> Pack | None:
    """The member's pack as stored (no overlay), or None. From this process's cache when the
    stored segments still have the versions it holds."""
    P = models.VectorPack
    params = (models.scoped_tenant_id(), workspace_name, kind, observer, observed)
    hit = _cache.get(params)
    if hit is not None:
        rows = (
            await db.execute(
                select(P.seg, P.version, P.wm_xid, P.built_at)
                .where(*_key(kind, workspace_name, observer, observed))
                .order_by(P.seg)
            )
        ).all()
        if tuple((r[0], r[1]) for r in rows) == hit[0]:
            pack = hit[1]
            # A fold that found nothing to write moved only these two; they hold for the copy.
            pack.wm_xid, pack.built_at = rows[0][2], rows[0][3]
            if (
                params in _cache
            ):  # another recall may have evicted it while this one waited
                _cache.move_to_end(params)
            counts["cache_hit"] += 1
            return pack
    rows = await _fetch_binary(db, params)
    if not rows:
        _cache.pop(params, None)
        return None
    counts["cache_miss"] += 1
    pack = _decode(kind, rows)
    _cache_put(params, tuple((r["seg"], r["version"]) for r in rows), pack)
    return pack


# ---------------------------------------------------------------- source rows


def _fact_query(workspace_name: str, observer: str, observed: str) -> Any:
    from src.crud.hybrid_context import fact_said_at, stored_tsv
    from src.crud.lifecycle import live_document_row

    D = models.Document
    return select(
        D.id,
        fact_said_at(D),
        D.recorded_at,
        D.created_at,
        D.session_name,
        D.content,
        cast(stored_tsv(D), Text),
        D.valid_to,
        D.superseded_by,
        D.valid_from,
        D.embedding,
    ).where(
        D.tenant_id == models.scoped_tenant_id(),
        D.workspace_name == workspace_name,
        live_document_row(workspace_name, peer_pair=(observer, observed)),
    )


def _message_query(workspace_name: str, observed: str) -> Any:
    from src.crud.hybrid_context import stored_tsv
    from src.crud.lifecycle import live_message_row

    M, C = models.Message, models.ConclusionSourceMessage
    cited_by = (
        select(func.array_agg(C.conclusion_id))
        .where(C.tenant_id == models.scoped_tenant_id(), C.message_id == M.public_id)
        .correlate(M)
        .scalar_subquery()
    )
    return select(
        M.public_id,
        M.created_at,
        M.session_name,
        M.content,
        cast(stored_tsv(M), Text),
        cited_by,
    ).where(
        M.tenant_id == models.scoped_tenant_id(),
        M.workspace_name == workspace_name,
        M.peer_name == observed,
        live_message_row(),
    )


def _embedding_query(workspace_name: str, observed: str) -> Any:
    E = models.MessageEmbedding
    return select(E.id, E.message_id, E.embedding).where(
        E.tenant_id == models.scoped_tenant_id(),
        E.workspace_name == workspace_name,
        E.peer_name == observed,
        E.embedding.isnot(None),
    )


async def _source(
    db: Any,
    kind: str,
    workspace_name: str,
    observer: str,
    observed: str,
    ids: list[str] | None,
) -> tuple[list[Row], list[tuple[str, str, np.ndarray]]]:
    """Current live rows (all, or ``ids`` only) and their vectors (vector id, row id, float32)."""
    from src.utils import keyword as kw

    rows: list[Row] = []
    vecs: list[tuple[str, str, np.ndarray]] = []
    if kind == FACT:
        D = models.Document
        q = _fact_query(workspace_name, observer, observed)
        if ids is not None:
            q = q.where(D.id.in_(ids))
        for rid, said, rec, created, session, content, tsv, vto, sup, vfrom, emb in (
            await db.execute(q)
        ).all():
            rows.append(
                Row(
                    rid,
                    us(said),
                    us(rec),
                    _req(created),
                    session,
                    content,
                    kw.parse_tsvector(tsv),
                    us(vto),
                    sup,
                    us(vfrom),
                )
            )
            if emb is not None:
                vecs.append((rid, rid, np.asarray(emb, dtype=np.float32)))
    else:
        M, E = models.Message, models.MessageEmbedding
        q = _message_query(workspace_name, observed)
        if ids is not None:
            q = q.where(M.public_id.in_(ids))
        for pid, created, session, content, tsv, cites in (await db.execute(q)).all():
            c = us(created)
            assert c is not None
            rows.append(
                Row(
                    pid,
                    c,
                    None,
                    c,
                    session,
                    content,
                    kw.parse_tsvector(tsv),
                    cited_by=tuple(sorted(cites or ())),
                )
            )
        live = {r.id for r in rows}
        eq = _embedding_query(workspace_name, observed)
        if ids is not None:
            eq = eq.where(E.message_id.in_(ids))
        for eid, mid, emb in (await db.execute(eq)).all():
            if mid in live:
                vecs.append((str(eid), mid, np.asarray(emb, dtype=np.float32)))
    return rows, vecs


# ---------------------------------------------------------------- recall: the view


@dataclass
class View:
    """A pack with the rows written since it was read laid over it."""

    pack: Pack
    dropped: np.ndarray  # (n,) bool: pack rows replaced or gone
    extra: list[Row]
    extra_vecs: list[tuple[str, str, np.ndarray]]

    def rows(self) -> list[Row]:
        keep = [r for r, d in zip(self.pack.rows, self.dropped, strict=True) if not d]
        return keep + self.extra

    def by_id(self) -> dict[str, Row]:
        return {r.id: r for r in self.rows()}


async def view(
    db: Any, pack: Pack, kind: str, workspace_name: str, observer: str, observed: str
) -> View | None:
    """The pack with every row changed at or after its watermark read again from the source
    (a deleted row drops out). None: read this member from the source tables instead (a
    workspace, peer or session of the member was tombstoned or restored since, or too many
    rows changed)."""
    C, PC = models.VectorPackChange, models.VectorPackParentChange
    tenant = models.scoped_tenant_id()
    changes = (
        await db.execute(
            select(C.item_id.label("v"), text("'c'"))
            .where(
                C.tenant_id == tenant,
                C.workspace_name == workspace_name,
                C.kind == kind,
                C.observer == observer,
                C.observed == observed,
                C.xid >= pack.wm_xid,
            )
            .union_all(
                select(PC.kind + ":" + PC.name, text("'p'")).where(
                    PC.tenant_id == tenant,
                    PC.workspace_name == workspace_name,
                    PC.xid >= pack.wm_xid,
                )
            )
        )
    ).all()
    parents = {v for v, t in changes if t == "p"}
    peers = (
        {f"peer:{observer}", f"peer:{observed}"} if observer else {f"peer:{observed}"}
    )
    if (
        any(p.startswith("workspace:") for p in parents)
        or parents & peers
        or any(
            p.startswith("session:") and p[len("session:") :] in pack.sessions
            for p in parents
        )
    ):
        counts["parent_change"] += 1
        return None
    ids = sorted({v for v, t in changes if t == "c"})
    if len(ids) > OVERLAY_MAX:
        return None
    dropped = np.zeros(len(pack), dtype=bool)
    extra: list[Row] = []
    extra_vecs: list[tuple[str, str, np.ndarray]] = []
    if ids:
        for i in ids:
            j = pack.index.get(i)
            if j is not None:
                dropped[j] = True
        extra, extra_vecs = await _source(
            db, kind, workspace_name, observer, observed, ids
        )
        counts["overlay_rows"] += len(ids)
    return View(pack, dropped, extra, extra_vecs)


# ---------------------------------------------------------------- recall: certified vector lists


async def vector_list(
    db: Any, v: View, eligible: set[str], embedding: list[float], top: int
) -> list[tuple[str, str]]:
    """The exact scan's best ``top`` vectors among rows in ``eligible``, as (row id, vector
    id), ordered by (cosine distance, row id) as Postgres orders them (facts: id; messages:
    message_id, the row id). Exact distances are read only where the error bounds overlap."""
    pack = v.pack
    q = np.asarray(embedding, dtype=np.float64)
    q = q / max(float(np.linalg.norm(q)), 1e-12)
    # pack vectors of eligible, not-dropped rows
    ok = ~v.dropped[pack.vec_row] if len(pack.vec_row) else np.zeros(0, bool)
    if len(ok):
        elig_rows = np.array(
            [pack.rows[i].id in eligible for i in range(len(pack))], dtype=bool
        )
        ok &= elig_rows[pack.vec_row]
    idx = np.nonzero(ok)[0]
    s = _scores(pack.q16[idx], pack.scale[idx], q) if len(idx) else np.zeros(0)
    e = pack.resid[idx].astype(np.float64) + SQL_FLOAT_MARGIN
    rid = [pack.rows[pack.vec_row[i]].id for i in idx]
    vid = [pack.vec_ids[i] for i in idx]
    for vec_id, row_id, vec in v.extra_vecs:
        if row_id not in eligible:
            continue
        x = vec.astype(np.float64)
        s = np.append(s, float(x @ q) / max(float(np.linalg.norm(x)), 1e-12))
        e = np.append(e, SQL_FLOAT_MARGIN)
        rid.append(row_id)
        vid.append(vec_id)
    n = len(s)
    if n == 0:
        return []
    lo, hi = s - e, s + e
    if n > top:
        t = np.partition(lo, n - top)[n - top]  # the top-th largest lower bound
        cand = np.nonzero(hi >= t)[0]
    else:
        cand = np.arange(n)
    order = cand[np.argsort(-hi[cand], kind="stable")]
    groups: list[list[int]] = []
    floor = np.inf
    for i in order:
        if groups and hi[i] >= floor:
            groups[-1].append(int(i))
            floor = min(floor, lo[i])
        else:
            groups.append([int(i)])
            floor = lo[i]
    ambiguous = [i for g in groups if len(g) > 1 for i in g]
    exact: dict[int, float] = {}
    if ambiguous:
        counts["ambiguous"] += len(ambiguous)
        by_vid = await _exact_distances(
            db, v.pack.kind, [vid[i] for i in ambiguous], embedding
        )
        exact = {i: by_vid[vid[i]] for i in ambiguous}
    out: list[tuple[str, str]] = []
    for g in groups:
        if len(g) > 1:
            g = sorted(g, key=lambda i: (exact[i], rid[i]))
        out.extend((rid[i], vid[i]) for i in g)
        if len(out) >= top:
            break
    return out[:top]


async def _exact_distances(
    db: Any, kind: str, vec_ids: list[str], embedding: list[float]
) -> dict[str, float]:
    if kind == FACT:
        D = models.Document
        rows = (
            await db.execute(
                select(D.id, D.embedding.cosine_distance(embedding) + 0).where(
                    D.tenant_id == models.scoped_tenant_id(), D.id.in_(vec_ids)
                )
            )
        ).all()
        return {str(r[0]): float(r[1]) for r in rows}
    E = models.MessageEmbedding
    rows = (
        await db.execute(
            select(E.id, E.embedding.cosine_distance(embedding) + 0).where(
                E.tenant_id == models.scoped_tenant_id(),
                E.id.in_([int(i) for i in vec_ids]),
            )
        )
    ).all()
    return {str(r[0]): float(r[1]) for r in rows}


# ---------------------------------------------------------------- building and folding


def _encode(
    kind: str,
    rows: list[Row],
    vecs: list[tuple[str, int, np.ndarray, float, float]],
    dims: int,
) -> dict[str, Any]:
    """One segment's columns. ``vecs``: (vector id, local row index, int16 row, scale, resid)."""
    return {
        "n": len(rows),
        "nv": len(vecs),
        "dims": dims,
        "item_ids": [r.id for r in rows],
        "vec_ids": [x[0] for x in vecs],
        "vec_rows": np.array([x[1] for x in vecs], dtype=np.int32).tobytes(),
        "vecs": (
            np.stack([x[2] for x in vecs]) if vecs else np.zeros((0, dims), np.int16)
        )
        .astype(np.int16)
        .tobytes(),
        "scales": np.array([x[3] for x in vecs], dtype=np.float32).tobytes(),
        "resid": np.array([x[4] for x in vecs], dtype=np.float32).tobytes(),
        "meta": json.dumps(
            [r.meta(kind) for r in rows], separators=(",", ":")
        ).encode(),
        "version": secrets.randbits(62),
    }


def _quantized(
    vecs: list[tuple[str, str, np.ndarray]],
) -> dict[str, list[tuple[str, np.ndarray, float, float]]]:
    """row id -> [(vector id, int16 row, scale, resid)]."""
    out: dict[str, list[tuple[str, np.ndarray, float, float]]] = {}
    if not vecs:
        return out
    q16, scale, resid = quantize(np.stack([v[2] for v in vecs]))
    for k, (vec_id, row_id, _) in enumerate(vecs):
        out.setdefault(row_id, []).append(
            (vec_id, q16[k], float(scale[k]), float(resid[k]))
        )
    return out


async def _write(
    db: Any,
    kind: str,
    workspace_name: str,
    observer: str,
    observed: str,
    segs: dict[int, dict[str, Any]],
    wm: int,
) -> None:
    P = models.VectorPack
    for seg, cols in segs.items():
        stmt = insert(P).values(
            tenant_id=models.scoped_tenant_id(),
            workspace_name=workspace_name,
            kind=kind,
            observer=observer,
            observed=observed,
            seg=seg,
            wm_xid=wm,
            built_at=func.now(),
            **cols,
        )
        await db.execute(
            stmt.on_conflict_do_update(
                index_elements=[
                    P.tenant_id,
                    P.workspace_name,
                    P.kind,
                    P.observer,
                    P.observed,
                    P.seg,
                ],
                set_={c: stmt.excluded[c] for c in (*cols, "wm_xid", "built_at")},
            )
        )


async def refresh(
    db: Any,
    kind: str,
    workspace_name: str,
    observer: str,
    observed: str,
    *,
    full: bool = False,
    only_existing: bool = False,
) -> int:
    """Bring the member's pack up to date in ``db``'s transaction (the caller commits): fold
    the rows changed since its watermark into the segments that hold them, or build it from
    scratch (``full``, or no pack). Returns the rows written; -1 when another session holds
    the member's pack lock."""
    key = f"vector_pack:{models.scoped_tenant_id()}:{workspace_name}:{kind}:{observer}:{observed}"
    if not await db.scalar(
        select(func.pg_try_advisory_xact_lock(func.hashtextextended(key, 0)))
    ):
        return -1
    P, C = models.VectorPack, models.VectorPackChange
    if not only_existing and not await ensure_key(
        db, kind, workspace_name, observer, observed
    ):
        return -1
    # Every transaction below this xid had committed before anything below is read.
    wm = int(await db.scalar(_PG_XMIN))
    dims = settings.EMBEDDING.VECTOR_DIMENSIONS
    old = None if full else await load(db, kind, workspace_name, observer, observed)
    if old is None and only_existing:
        return 0
    ids: list[str] = []
    if old is not None and not full:
        ids = sorted(
            {
                r[0]
                for r in (
                    await db.execute(
                        select(C.item_id).where(
                            C.tenant_id == models.scoped_tenant_id(),
                            C.workspace_name == workspace_name,
                            C.kind == kind,
                            C.observer == observer,
                            C.observed == observed,
                            C.xid >= old.wm_xid,
                        )
                    )
                ).all()
            }
        )
        if len(ids) > OVERLAY_MAX:
            old = None  # cheaper to read the member again
    if old is None:
        rows, vecs = await _source(db, kind, workspace_name, observer, observed, None)
        rows.sort(key=lambda r: (r.created, r.id))
        qv = _quantized(vecs)
        segs: dict[int, dict[str, Any]] = {}
        for s, i in enumerate(range(0, max(len(rows), 1), SEGMENT_ROWS)):
            part = rows[i : i + SEGMENT_ROWS]
            local = [
                (vid, j, q, sc, rs)
                for j, r in enumerate(part)
                for vid, q, sc, rs in qv.get(r.id, [])
            ]
            segs[s] = _encode(kind, part, local, dims)
        await db.execute(
            delete(P).where(*_key(kind, workspace_name, observer, observed))
        )
        await _write(db, kind, workspace_name, observer, observed, segs, wm)
        written = len(rows)
    else:
        written = 0
        if ids:
            fresh, vecs = await _source(
                db, kind, workspace_name, observer, observed, ids
            )
            qv = _quantized(vecs)
            by_seg: dict[int, list[int]] = {}
            for i in range(len(old.rows)):
                by_seg.setdefault(int(old.row_seg[i]), []).append(i)
            changed = set(ids)
            fresh_by_id = {r.id: r for r in fresh}
            last = max(by_seg) if by_seg else 0
            dirty: dict[
                int, list[tuple[Row, list[tuple[str, np.ndarray, float, float]]]]
            ] = {}
            old_vecs: dict[int, list[tuple[str, np.ndarray, float, float]]] = {}
            for k, ri in enumerate(old.vec_row):
                old_vecs.setdefault(int(ri), []).append(
                    (
                        old.vec_ids[k],
                        old.q16[k],
                        float(old.scale[k]),
                        float(old.resid[k]),
                    )
                )
            for seg, members in by_seg.items():
                if any(old.rows[i].id in changed for i in members):
                    out = []
                    for i in members:
                        r = old.rows[i]
                        if r.id in changed:
                            if r.id in fresh_by_id:
                                out.append((fresh_by_id[r.id], qv.get(r.id, [])))
                        else:
                            out.append((r, old_vecs.get(i, [])))
                    dirty[seg] = out
            new = [r for r in fresh if r.id not in old.index]
            new.sort(key=lambda r: (r.created, r.id))
            for r in new:
                tail = dirty.get(last)
                if tail is None:
                    tail = [
                        (old.rows[i], old_vecs.get(i, [])) for i in by_seg.get(last, [])
                    ]
                if len(tail) >= SEGMENT_ROWS:
                    last += 1
                    tail = []
                tail.append((r, qv.get(r.id, [])))
                dirty[last] = tail
            segs = {}
            for seg, members in dirty.items():
                rows_ = [m[0] for m in members]
                local = [
                    (vid, j, q, sc, rs)
                    for j, (_, vs) in enumerate(members)
                    for vid, q, sc, rs in vs
                ]
                segs[seg] = _encode(kind, rows_, local, dims)
            await _write(db, kind, workspace_name, observer, observed, segs, wm)
            written = len(fresh)
        await db.execute(
            update(P)
            .where(*_key(kind, workspace_name, observer, observed))
            .values(wm_xid=wm, built_at=func.now())
        )
    # Changes below the watermark are in the pack now.
    await db.execute(
        delete(C).where(
            C.tenant_id == models.scoped_tenant_id(),
            C.workspace_name == workspace_name,
            C.kind == kind,
            C.observer == observer,
            C.observed == observed,
            C.xid < wm,
        )
    )
    return written


KEY_WAIT_S = 30.0


async def ensure_key(
    db: Any, kind: str, workspace_name: str, observer: str, observed: str
) -> bool:
    """Make sure the triggers log this member's writes before its first pack is read. The key
    row is committed on its own connection; then this waits until every transaction that was
    running at that commit has ended: a write whose trigger ran before the key existed is
    then visible to the pack's read, and every later write is logged. False: one of them ran
    past KEY_WAIT_S; the key is removed again and the caller builds no pack this time. Called
    under the member's pack lock (refresh), so one caller at a time per member."""
    K = models.VectorPackKey
    cond = (
        K.tenant_id == models.scoped_tenant_id(),
        K.workspace_name == workspace_name,
        K.kind == kind,
        K.observer == observer,
        K.observed == observed,
    )
    if await db.scalar(select(func.count()).select_from(K).where(*cond)):
        return True
    async with tracked_db("vector_pack.key") as kdb:
        await kdb.execute(
            insert(K)
            .values(
                tenant_id=models.scoped_tenant_id(),
                workspace_name=workspace_name,
                kind=kind,
                observer=observer,
                observed=observed,
            )
            .on_conflict_do_nothing()
        )
        await kdb.commit()
        running = await kdb.scalar(text(_RUNNING_AT_NOW))
        await kdb.commit()
    if not await wait_for_xids(db, running or []):
        counts["key_wait_timeout"] += 1
        logger.warning(
            "vector pack build skipped: a transaction older than its key ran past %ss",
            KEY_WAIT_S,
        )
        async with tracked_db("vector_pack.key") as kdb:
            await kdb.execute(delete(K).where(*cond))
            await kdb.commit()
        return False
    return True


# The transactions running now (xids, as text). A snapshot lists only the running xids below
# its xmax (the latest completed + 1); the ones from xmax up to a fresh xid of our own are
# checked one by one. Our own (the fresh one) is left out.
_RUNNING_AT_NOW = (
    "WITH s AS (SELECT pg_current_snapshot() AS snap, pg_current_xact_id() AS me)"
    " SELECT coalesce(array_agg(x::text), '{}') FROM ("
    "  SELECT x FROM s, pg_snapshot_xip(s.snap) x"
    "  UNION"
    "  SELECT g::text::xid8 FROM s, generate_series(pg_snapshot_xmax(s.snap)::text::bigint,"
    "   s.me::text::bigint - 1) g WHERE pg_xact_status(g::text::xid8) = 'in progress'"
    " ) r"
)
_STILL_RUNNING = text(
    "SELECT count(*) FROM unnest(CAST(:xids AS text[])) x"
    " WHERE pg_xact_status(x::xid8) = 'in progress'"
    " AND x::xid8 IS DISTINCT FROM pg_current_xact_id_if_assigned()"
)


async def wait_for_xids(db: Any, xids: list[str]) -> bool:
    """Wait until none of ``xids`` is still running (``db``'s own transaction excepted).
    False after KEY_WAIT_S."""
    deadline = time.monotonic() + KEY_WAIT_S
    while xids and await db.scalar(_STILL_RUNNING, {"xids": xids}):
        if time.monotonic() > deadline:
            return False
        await asyncio.sleep(0.05)
    return True


# ---------------------------------------------------------------- builder (deriver)

# The packs the builder looks after: the fact pack of every live collection that holds a live
# fact, and the message pack of each such collection's observed peer (the same set as
# scripts/build_vector_packs.py). A pack needs work when it is missing, when a session, peer or
# workspace of its workspace changed since it was read (recall reads SQL for it until it is
# rebuilt; any session of the workspace counts, as a Sam workspace holds one member), or when
# a change logged for it waited longer than :age (no deriver pass folded it). Most recent fact
# first. Cross-tenant: run on service_db.
_TARGETS_SQL = """
WITH live AS (
  SELECT c.tenant_id AS t, c.workspace_name AS ws, c.observer AS o, c.observed AS d,
         c.newest_explicit_at AS act
  FROM collections c
  WHERE EXISTS (SELECT 1 FROM workspaces w WHERE w.tenant_id = c.tenant_id
                AND w.name = c.workspace_name AND w.deleted_at IS NULL)
    AND EXISTS (SELECT 1 FROM peers p WHERE p.tenant_id = c.tenant_id
                AND p.workspace_name = c.workspace_name AND p.name = c.observer AND p.deleted_at IS NULL)
    AND EXISTS (SELECT 1 FROM peers p WHERE p.tenant_id = c.tenant_id
                AND p.workspace_name = c.workspace_name AND p.name = c.observed AND p.deleted_at IS NULL)
    AND EXISTS (SELECT 1 FROM documents x WHERE x.tenant_id = c.tenant_id
                AND x.workspace_name = c.workspace_name AND x.observer = c.observer
                AND x.observed = c.observed AND x.deleted_at IS NULL)
), keys AS (
  SELECT t, ws, 'fact' AS kind, o, d, act FROM live
  UNION ALL
  SELECT t, ws, 'message', '', d, max(act) FROM live GROUP BY t, ws, d
), state AS (
  SELECT k.*, p.wm_xid,
    p.wm_xid IS NOT NULL AND EXISTS (
      SELECT 1 FROM vector_pack_parent_changes pc
      WHERE pc.tenant_id = k.t AND pc.workspace_name = k.ws AND pc.xid >= p.wm_xid
        AND (pc.kind IN ('workspace', 'session') OR (pc.kind = 'peer' AND pc.name IN (k.o, k.d)))
    ) AS parent,
    p.wm_xid IS NOT NULL AND EXISTS (
      SELECT 1 FROM vector_pack_changes ch
      WHERE ch.tenant_id = k.t AND ch.workspace_name = k.ws AND ch.kind = k.kind
        AND ch.observer = k.o AND ch.observed = k.d AND ch.xid >= p.wm_xid
        AND ch.changed_at < now() - make_interval(secs => :age)
    ) AS stale
  FROM keys k
  LEFT JOIN vector_packs p ON p.tenant_id = k.t AND p.workspace_name = k.ws AND p.kind = k.kind
    AND p.observer = k.o AND p.observed = k.d AND p.seg = 0
)
"""
_TARGETS = text(
    _TARGETS_SQL
    + "SELECT t, ws, kind, o, d, wm_xid IS NULL AS missing, parent FROM state"
    " WHERE wm_xid IS NULL OR parent OR stale"
    " ORDER BY act DESC NULLS LAST, t, ws, d, kind LIMIT :n"
)
_COVERAGE = text(
    _TARGETS_SQL + "SELECT count(DISTINCT (t, ws, d)),"
    " count(DISTINCT (t, ws, d)) FILTER (WHERE wm_xid IS NULL),"
    " count(*) FILTER (WHERE parent), count(*) FILTER (WHERE stale) FROM state"
)


@dataclass(frozen=True)
class Target:
    tenant: str
    workspace_name: str
    kind: str
    observer: str
    observed: str
    missing: bool
    parent: bool

    @property
    def member(self) -> tuple[str, str, str]:
        return (self.tenant, self.workspace_name, self.observed)

    @property
    def reason(self) -> str:
        return "missing" if self.missing else "parent" if self.parent else "fold"


async def targets(limit: int = 50) -> list[Target]:
    """Packs that need the builder, most recently active member first (see _TARGETS_SQL)."""
    from src.dependencies import service_db

    async with service_db("vector_pack.build.targets", read_only=True) as db:
        rows = await db.execute(
            _TARGETS, {"age": settings.TEMPORAL.VECTOR_PACK_FOLD_AGE_S, "n": limit}
        )
        return [Target(*r) for r in rows.all()]


async def coverage() -> dict[str, int]:
    """Members (live collections' observed peers with a live fact), members with a pack
    missing, packs waiting on a parent change, packs with a stale change. Counts only."""
    from src.dependencies import service_db

    async with service_db("vector_pack.build.coverage", read_only=True) as db:
        r = (
            await db.execute(
                _COVERAGE, {"age": settings.TEMPORAL.VECTOR_PACK_FOLD_AGE_S}
            )
        ).one()
    return {"members": r[0], "missing": r[1], "parent": r[2], "stale": r[3]}


# A member the builder handled is not handled again before this (per process). Its pack's
# watermark is the snapshot xmin, so while an older transaction runs anywhere in the cluster a
# change can stay at or above it after the rebuild or fold, and the member would come first
# again at every turn. A later deriver fold moves the watermark on. Same wait after a failure.
BUILD_RETRY_S = 900.0
_build_backoff: dict[tuple[str, str, str], float] = {}


async def build_next() -> int:
    """Build or bring up to date every pack of one member that needs it (missing: built;
    parent change: rebuilt; stale changes: folded), the most recently active member first.
    Returns the packs written (at least 1 when it tried a member); 0 when no member needs
    work. Errors are logged. The member then waits BUILD_RETRY_S before its next turn."""
    from src.db import tenant_context

    now = time.monotonic()
    for k, until in list(_build_backoff.items()):
        if until <= now:
            del _build_backoff[k]
    todo = [t for t in await targets() if t.member not in _build_backoff]
    if not todo:
        return 0
    member = todo[0].member
    mine = [t for t in todo if t.member == member]
    written = rows = 0
    failed = False
    t0 = time.perf_counter()
    token = tenant_context.set(member[0])
    try:
        for t in mine:
            try:
                async with tracked_db("vector_pack.build") as db:
                    n = await refresh(
                        db,
                        t.kind,
                        t.workspace_name,
                        t.observer,
                        t.observed,
                        full=t.missing or t.parent,
                    )
                    await db.commit()
            except Exception:  # noqa: BLE001 - one member's failure must not stop the builder
                logger.exception("vector pack build failed")
                failed = True
                continue
            if n < 0:
                failed = True  # lock held or key wait timed out
            else:
                written += 1
                rows += n
                counts["built_" + t.reason] += 1
    finally:
        tenant_context.reset(token)
    _build_backoff[member] = time.monotonic() + BUILD_RETRY_S
    logger.info(
        "vector pack build: workspace %s packs %d of %d rows %d in %.2fs (%s)%s",
        member[1],
        written,
        len(mine),
        rows,
        time.perf_counter() - t0,
        ",".join(sorted({t.reason for t in mine})),
        " (failed or skipped)" if failed else "",
    )
    return max(written, 1) if mine else 0


_DROP = text(
    "TRUNCATE vector_pack_keys, vector_pack_changes, vector_packs, vector_pack_parent_changes"
)


async def drop_all() -> bool:
    """Empty the pack tables when any key is left (rollback: TEMPORAL_VECTOR_PACK_DROP with
    the switch off). One TRUNCATE under a 2 s lock timeout; a timeout is logged and the next
    call tries again. True when it emptied them."""
    from src.dependencies import service_db

    async with service_db("vector_pack.drop") as db:
        if not await db.scalar(text("SELECT EXISTS (SELECT 1 FROM vector_pack_keys)")):
            return False
        await db.execute(text("SET LOCAL lock_timeout = '2s'"))
        try:
            await db.execute(_DROP)
            await db.commit()
        except Exception:  # noqa: BLE001 - a lock timeout: the next call tries again
            await db.rollback()
            logger.warning("vector pack drop: lock not granted, trying again later")
            return False
    cache_clear()
    logger.info("vector pack drop: pack tables emptied")
    return True


async def fold_after_write(
    workspace_name: str, observers: list[str], observed: str
) -> None:
    """After a deriver pass: fold its writes into the packs that exist (the facts of each
    observer's collection about ``observed``, and observed's messages), so a recall re-reads
    at most the writes of the pass since. Does nothing with TEMPORAL_VECTOR_PACK off; errors
    are logged (the change log still covers every write)."""
    if not settings.TEMPORAL.VECTOR_PACK:
        return
    targets = [(FACT, o, observed) for o in observers] + [(MESSAGE, "", observed)]
    for kind, observer, obs in targets:
        try:
            async with tracked_db("vector_pack.fold") as db:
                await refresh(
                    db, kind, workspace_name, observer, obs, only_existing=True
                )
                await db.commit()
        except Exception:  # noqa: BLE001
            logger.exception("vector pack fold failed")
