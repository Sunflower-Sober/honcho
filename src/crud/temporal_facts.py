"""Give new conclusions their time, and close the ones a newer conclusion contradicts (our fork).

Runs after the deriver saves a batch, per observer collection:

1. Pending rows are the collection's live conclusions with ``recorded_at IS NULL``: the
   ones this step has not finished (new ones, ones a failed run left, ones the dreamer
   wrote). For each: ``recorded_at`` = time of the latest message it cites (when the peer
   said it; the batch's own time is often days later for imported history), relative
   dates in the text get their absolute date (``utils.temporal.anchor``), and
   ``valid_from`` = the date the text implies, else ``recorded_at``.
2. Candidates per pending row: current conclusions (``valid_to IS NULL``) already
   processed, the 4 nearest by cosine distance (<= 0.5) and the 2 best keyword matches
   that are also within 0.6.
   Pending rows said before this one (same run) are candidates too, so a fact can still be
   closed by one learned in the same run.
3. One LLM call for the batch, over only the new facts that have candidates (none: no
   call), says which old facts each new fact makes no longer true. Graphiti does the
   same edge invalidation per new edge.
4. In the same transaction: close each old fact (``valid_to`` = the new fact's
   ``valid_from``, ``superseded_by`` = its id) when the old fact started no later than the
   new one; when the new fact is about an earlier time than the old one, the new fact is
   the one closed. Then mark the pending rows done (``recorded_at`` set).

The deriver runs this once per peer's backlog, not after every batch (``more_work_pending``): while
representation work for the same observed peer that was queued after this batch waits for a batch
that has not started (more batches of this session, or another session's that no worker holds), it
defers, and that later batch runs it over every pending row (in runs of PENDING_LIMIT, oldest said
first, so a fact can be closed by a later one of the same backlog). Upstream makes one LLM call per
batch; per batch this step made a second one. Deferring never strands rows: each deferral points at
a batch that saves after the check and then runs the step.

The marker (``recorded_at``) is written last, in the same transaction as the closes, so a
failed LLM call leaves the rows pending and the next batch for the collection retries
them, at most MAX_ATTEMPTS failed runs per row (MAX_TIMEOUTS when every attempt timed out; then the row is marked done without a check). One run at a time per collection keeps two deriver workers (two
sessions of one peer) from judging the same rows at once: a lease on the collection row
(``temporal_lease`` in its internal_metadata, with an expiry), not a lock, so no connection is
held while it waits or while the LLM runs. A worker that finds the lease taken returns at once
and the holder, which looks for pending rows again after it releases the lease, takes this
worker's rows. Waiting on an advisory lock held a pool connection per waiter, which used up the
deriver's pool on heavy backfills.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import logging
import time
import uuid
from dataclasses import dataclass, field
from inspect import cleandoc
from typing import Any

import numpy as np
from pydantic import BaseModel, Field
from sqlalchemy import (
    Float,
    Text,
    exists,
    func,
    literal,
    or_,
    select,
    text,
    update,
)
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import aliased

from src import models
from src.config import settings
from src.crud.lifecycle import live_document_row
from src.db import tenant_context
from src.dependencies import service_db, tracked_db
from src.llm import honcho_llm_call
from src.llm.types import LLMTelemetryContext
from src.telemetry import prometheus_metrics
from src.telemetry.events.llm import CallPurpose
from src.utils import keyword as kw
from src.utils import temporal
from src.utils.work_unit import construct_work_unit_key

logger = logging.getLogger(__name__)

PENDING_LIMIT = 100  # rows judged per LLM call; apply_temporal_backlog runs until none is left
MAX_RUNS = 20  # LLM calls per backlog pass at most; the rest waits for the next batch
VECTOR_CANDIDATES = 4
# Cosine distance under which an old fact can be the one a new fact replaces. Wider than dedup
# (near-identical) on purpose: "works at X" vs "quit X".
VECTOR_MAX_DISTANCE = 0.5
# Keyword matches only count when they are also semantically near: a shared word alone ("work",
# "mum") is weak evidence.
KEYWORD_CANDIDATES = 2
KEYWORD_MAX_DISTANCE = 0.6
POOL_CHUNK = 10_000  # pool rows per read in the candidate lookup (memory bound)


class SupersedeChoice(BaseModel):
    new: int = Field(description="Number of the NEW fact (N<number>), as an integer")
    old: list[int] = Field(default_factory=list, description="Numbers of the OLD facts (O<number>) it makes no longer true")


class SupersedeOutput(BaseModel):
    closes: list[SupersedeChoice] = Field(default_factory=list)


@dataclass
class Old:
    id: str
    content: str
    said_at: dt.datetime
    valid_from: dt.datetime


@dataclass
class Pending:
    id: str
    content: str
    said_at: dt.datetime
    valid_from: dt.datetime
    embedding: list[float] | None
    new_content: str | None = None
    closed_by: Old | None = None
    waiting: bool = False  # failed recently (NOT_BEFORE_KEY): only a candidate in this run
    closed_already: bool = False  # a newer fact closed it while it waited: done, not judged


@dataclass
class TemporalResult:
    processed: int = 0
    candidates: int = 0
    closed: int = 0
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    closes: list[tuple[str, str]] = field(default_factory=list)  # (closed id, by id)
    ms_candidates: float = 0.0
    ms_llm: float = 0.0
    ms_total: float = 0.0
    lock_wait_ms: float = 0.0  # time to try the collection lock (it never waits)
    lease_lost: bool = False
    busy: bool = False  # another worker held the collection's lock; it takes these rows
    failed: bool = False  # the LLM call failed; the rows stay pending
    no_slot: bool = False  # every run slot (TEMPORAL_MAX_CONCURRENT_RUNS) was busy; rows stay pending
    self_pairs: int = 0  # pairs the judge proposed of a fact with itself, dropped
    cycles_skipped: int = 0  # closes skipped because they would close a cycle in this run


def _closes_new(new: Pending, old: Old) -> bool:
    """Whether the pair closes the NEW row (by the old one) rather than the OLD row: the old
    fact was said after the new one, or the new fact is about a time before the old one
    started and before it was said."""
    old_from, old_said = _utc(old.valid_from), _utc(old.said_at)
    return old_said > _utc(new.said_at) or (new.valid_from < old_from and new.valid_from < old_said)


def _leads_back(closer_of: dict[str, str], closer: str, row: str) -> bool:
    """Whether `closer` is `row` or is closed, through this run's closes, by a chain that
    reaches `row`: closing `row` by `closer` would then make a cycle."""
    seen: set[str] = set()
    while closer not in seen:
        if closer == row:
            return True
        seen.add(closer)
        nxt = closer_of.get(closer)
        if nxt is None:
            return False
        closer = nxt
    return False


def supersede_prompt(peer: str, new: list[Pending], old: list[Old]) -> str:
    new_lines = "\n".join(
        f"N{i + 1} [said {p.said_at.date().isoformat()}] {p.new_content or p.content}" for i, p in enumerate(new)
    )
    old_lines = "\n".join(f"O{i + 1} [said {o.said_at.date().isoformat()}] {o.content}" for i, o in enumerate(old))
    return cleandoc(
        f"""
        You keep a timeline of facts about {peer}. NEW facts were just learned; OLD facts are
        currently believed true. For each NEW fact, list the OLD facts it makes no longer true.

        An OLD fact is no longer true when the NEW fact and the OLD fact cannot both be true at
        the same time now: the same thing about {peer} changed (job, home, relationship,
        sobriety or use status, a quit, relapse or sober-since date, medication or dose, a plan
        that was cancelled or moved, a preference that reversed, a count or date that was
        corrected).

        NOT a reason to close an OLD fact:
        - the NEW fact adds detail, or is a separate event on another day;
        - the facts are about different people, things or time periods;
        - progress that keeps the OLD fact true (a longer streak from the same start date);
        - you are unsure. Only close what the NEW fact clearly replaces.

        Close an OLD fact only when ALL of these hold:
        1. Both facts are about the same subject (the same person, thing, plan or habit).
        2. Both state the same attribute of it (for example: employer, home, partner, use status, quit or
           sober-since date, medication and dose, the date or place of one plan, a stated preference).
        3. The NEW fact states a different current value of that attribute, so the OLD value no longer holds.
        If any of these is not clearly true, do not close it.

        Return only NEW facts that close at least one OLD fact, using their numbers.

        NEW facts:
        {new_lines}

        OLD facts:
        {old_lines}
        """
    )


def _said_at(cited: dt.datetime | None, metadata: dict | None, created_at: dt.datetime) -> dt.datetime:
    if cited is not None:
        return cited if cited.tzinfo else cited.replace(tzinfo=dt.UTC)
    raw = (metadata or {}).get("message_created_at")
    parsed = temporal.parse_when(raw) if isinstance(raw, str) else None
    t = parsed or created_at
    return t if t.tzinfo else t.replace(tzinfo=dt.UTC)


def _utc(t: dt.datetime) -> dt.datetime:
    return t if t.tzinfo else t.replace(tzinfo=dt.UTC)


async def _candidates(
    db: AsyncSession, tenant: str, workspace_name: str, observer: str, observed: str,
    pending: list[Pending], old_by_id: dict[str, Old],
) -> list[list[str]]:
    """Candidate old facts for every pending row, in three statements for the whole run (lexemes,
    the pool, keyword ranks) instead of two scans of the collection per row. Same rule as before:
    for pending row i, current live conclusions already processed, or pending rows said before it;
    the VECTOR_CANDIDATES nearest within VECTOR_MAX_DISTANCE (exact cosine distances, as before) and
    the KEYWORD_CANDIDATES best full-text matches (ts_rank, as before) within KEYWORD_MAX_DISTANCE,
    among the row's KEYWORD_PAIRS_PER_ROW nearest."""
    D = models.Document
    order = {p.id: i for i, p in enumerate(pending)}
    by_id = {p.id: p for p in pending}
    per_new: list[list[str]] = [[] for _ in pending]
    with_emb = [p for p in pending if p.embedding is not None]
    if not with_emb:
        return per_new

    def old_of(cid: str, content: str, recorded_at: dt.datetime | None, valid_from: dt.datetime | None) -> Old:
        q = by_id.get(cid)  # an earlier pending row: its times come from this run
        if q is not None:
            return Old(cid, q.new_content or q.content, q.said_at, q.valid_from)
        assert recorded_at is not None  # the pool's other rows are processed
        return Old(cid, content, recorded_at, valid_from or recorded_at)

    def allowed(pid: str, cid: str) -> bool:
        return cid not in order or order[cid] < order[pid]

    lex_rows = await db.execute(
        text("SELECT x.id, to_tsvector('english'::regconfig, x.c)::text "
             "FROM unnest(CAST(:ids AS text[]), CAST(:cs AS text[])) AS x(id, c)"),
        {"ids": [p.id for p in with_emb], "cs": [p.content for p in with_emb]},
    )
    tsq_of: dict[str, str] = {}
    for pid, tsv_text in lex_rows.all():
        lexemes = list(kw.parse_tsvector(tsv_text))
        if lexemes:
            tsq_of[pid] = " | ".join("'" + x.replace("'", "''") + "'" for x in lexemes)

    pending_ids = list(order)
    d = aliased(D, name="d")

    def pool() -> list[Any]:
        return [
            d.tenant_id == tenant,
            d.workspace_name == workspace_name,
            live_document_row(workspace_name, d, peer_pair=(observer, observed)),
            d.valid_to.is_(None),
            or_(d.recorded_at.isnot(None), d.id.in_(pending_ids)),
            d.embedding.isnot(None),
        ]

    # The pool (the collection's current, live, processed-or-pending facts) is read in chunks of
    # POOL_CHUNK rows, by id, with distances here. Chunks bound the memory for the largest
    # collections. vector_send gives the float4 values exactly as stored.
    q = np.array([p.embedding for p in with_emb], dtype=np.float32)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    cap = max(KEYWORD_PAIRS_PER_ROW, VECTOR_CANDIDATES)
    near: dict[str, list[tuple[float, str]]] = {}  # per pending row: the nearest allowed pool rows, at most cap
    last = ""
    while True:
        chunk = (await db.execute(
            select(d.id, func.vector_send(d.embedding)).where(*pool(), d.id > last).order_by(d.id).limit(POOL_CHUNK)
        )).all()
        if not chunk:
            break
        last = chunk[-1][0]
        mat = np.stack([np.frombuffer(r[1], dtype=">f4", offset=4) for r in chunk]).astype(np.float32)
        mat /= np.linalg.norm(mat, axis=1, keepdims=True)
        dist = 1.0 - q @ mat.T  # cosine distance, as pgvector's <=>
        del mat
        for row, p in enumerate(with_emb):
            drow = dist[row]
            hits = near.setdefault(p.id, [])
            for j in np.flatnonzero(drow <= KEYWORD_MAX_DISTANCE):
                cid = chunk[j][0]
                if allowed(p.id, cid):
                    hits.append((float(drow[j]), cid))
            if len(hits) > 2 * cap:
                hits.sort()
                del hits[cap:]
        del dist, chunk
    for pid in near:
        near[pid] = sorted(near[pid])[:cap]
    kept = sorted({cid for h in near.values() for _, cid in h})
    meta: dict[str, tuple[Any, ...]] = {}
    for i in range(0, len(kept), POOL_CHUNK):
        for r in (await db.execute(
            select(d.id, d.content, d.recorded_at, d.valid_from).where(*pool(), d.id.in_(kept[i:i + POOL_CHUNK]))
        )).all():
            meta[r[0]] = (r[1], r[2], r[3])
    vec_hits: dict[str, list[tuple[Any, ...]]] = {
        pid: [(dd, cid, *meta[cid]) for dd, cid in h if dd <= VECTOR_MAX_DISTANCE and cid in meta]
        for pid, h in near.items()
    }
    pair_pids: list[str] = []
    pair_cids: list[str] = []
    for pid, h in near.items():
        if pid in tsq_of:
            for _, cid in h:
                if cid in meta:
                    pair_pids.append(pid)
                    pair_cids.append(cid)

    # Keyword: full-text rank only for the pairs already within KEYWORD_MAX_DISTANCE, each
    # candidate's tsvector computed once.
    kw_hits: dict[str, list[tuple[Any, ...]]] = {}
    if pair_pids:
        rows = await db.execute(
            text(
                "WITH c AS MATERIALIZED (SELECT id, to_tsvector('english'::regconfig, content) AS tsv FROM documents "
                "  WHERE tenant_id = :t AND workspace_name = :w AND id = ANY(CAST(:cids AS text[]))), "
                "q AS (SELECT * FROM unnest(CAST(:qp AS text[]), CAST(:qs AS text[])) AS q(pid, q)), "
                "pr AS (SELECT * FROM unnest(CAST(:pp AS text[]), CAST(:pc AS text[])) AS pr(pid, cid)) "
                "SELECT pr.pid, pr.cid, ts_rank(c.tsv, to_tsquery('simple'::regconfig, q.q)) "
                "FROM pr JOIN q ON q.pid = pr.pid JOIN c ON c.id = pr.cid "
                "WHERE c.tsv @@ to_tsquery('simple'::regconfig, q.q)"
            ),
            {"t": tenant, "w": workspace_name, "cids": sorted(set(pair_cids)), "qp": list(tsq_of),
             "qs": list(tsq_of.values()), "pp": pair_pids, "pc": pair_cids},
        )
        for pid, cid, rk in rows.all():
            kw_hits.setdefault(pid, []).append((-float(rk), cid, *meta[cid]))

    for i, p in enumerate(pending):
        if p.embedding is None:
            continue
        ids: list[str] = []
        for _, cid, content, rec, vf in [h for h in sorted(vec_hits.get(p.id, []), key=lambda h: (h[0], h[1])) if allowed(p.id, h[1])][:VECTOR_CANDIDATES]:
            ids.append(cid)
            old_by_id.setdefault(cid, old_of(cid, content, rec, vf))
        if p.id in tsq_of:
            for _, cid, content, rec, vf in [h for h in sorted(kw_hits.get(p.id, []), key=lambda h: (h[0], h[1])) if allowed(p.id, h[1])][:KEYWORD_CANDIDATES]:
                if cid not in ids:
                    ids.append(cid)
                old_by_id.setdefault(cid, old_of(cid, content, rec, vf))
        per_new[i] = ids
    return per_new


# Each attempt of the supersede call is cut off at this, and a run makes at most CALL_ATTEMPTS
# attempts. The lease is renewed right before each attempt and again at the write, and outlasts
# one attempt with a margin for the pool read and the write.
SUPERSEDE_ATTEMPT_TIMEOUT_SECONDS = 150
CALL_ATTEMPTS = 3
ATTEMPT_PAUSES_SECONDS = (4, 8)  # before the 2nd and 3rd attempt
LEASE_SECONDS = SUPERSEDE_ATTEMPT_TIMEOUT_SECONDS + 180
# Failed runs a judged row goes through before it is marked done without a supersede check.
# Failures that would repeat (json_invalid, other) count toward MAX_ATTEMPTS. A run whose
# attempts all timed out counts toward MAX_TIMEOUTS (a prompt too big to finish fails the same
# way every time, but a slow provider is an outage, so the cap is higher). An HTTP error is an
# outage and never uses up rows. A row whose run failed and counted waits RETRY_WAIT_SECONDS
# before it is judged again, so it cannot hold back newer rows.
MAX_ATTEMPTS = 3
MAX_TIMEOUTS = 5
COUNTED_REASONS = ("json_invalid", "other")
TIMEOUTS_KEY = "temporal_timeouts"
# A judged row whose run failed waits this long before it is judged again. Meanwhile newer rows
# go ahead in time order, and the waiting row stays a candidate for them (so it can still be
# closed by a newer fact), but it is neither judged nor marked done.
RETRY_WAIT_SECONDS = 600
NOT_BEFORE_KEY = "temporal_not_before"


def _waiting(d: Any) -> Any:
    """SQL: the row failed a run less than RETRY_WAIT_SECONDS ago (NOT_BEFORE_KEY)."""
    return func.coalesce(d.internal_metadata[NOT_BEFORE_KEY].astext.cast(Float), 0) > func.extract(
        "epoch", func.now())
# A collection whose pending rows are this old and whose lease is free gets the step from the
# deriver's sweep (sweep_pending): a worker that found the lease taken leaves its rows to the
# holder, and a holder that failed, crashed or ran out of runs leaves them to the sweep.
SWEEP_MIN_AGE_SECONDS = 120
SWEEP_INTERVAL_SECONDS = 120
# After a failed sweep run (an outage does not use up rows, so the sweep would retry for ever),
# the collection waits before the next sweep: 120 s, doubled per failure, at most 30 min.
SWEEP_BACKOFF_FIRST_SECONDS = 120
SWEEP_BACKOFF_MAX_SECONDS = 1800
BACKOFF_KEY = "temporal_sweep_backoff"
KEYWORD_PAIRS_PER_ROW = 500  # nearest pool rows (within KEYWORD_MAX_DISTANCE) ranked by keyword per pending row
# The reasoning model's thinking counts against the cap.
SUPERSEDE_MAX_TOKENS = 8000
GIVE_UP_REASONS = ("json_invalid", "timeout", "http", "other")
LEASE_KEY = "temporal_lease"
ATTEMPTS_KEY = "temporal_attempts"


def failure_reason(exc: BaseException) -> str:
    """The give-up reason for a failed supersede call, from the exception (and its causes)."""
    seen: BaseException | None = exc
    while seen is not None:
        name = type(seen).__name__.lower()
        text_ = str(seen).lower()
        if "validationerror" in name or "json" in name or "json_invalid" in text_ or "structuredoutput" in name:
            return "json_invalid"
        if "timeout" in name or isinstance(seen, TimeoutError):
            return "timeout"
        if "http" in name or "status" in name or "connection" in name or "apierror" in name:
            return "http"
        seen = seen.__cause__ or seen.__context__
    return "other"


def give_up(rows: list[tuple[str, int]], *, reason: str, workspace_name: str, observer: str, observed: str) -> None:
    """Log and count conclusions marked done without a supersede check (row id, attempts)."""
    for row_id, attempts in rows:
        logger.warning(
            "temporal: conclusion %s in collection %s/%s/%s marked done WITHOUT a supersede check after %d failed runs (%s)",
            row_id, workspace_name, observer, observed, attempts, reason,
        )
    if rows:
        prometheus_metrics.record_temporal_given_up(reason=reason, count=len(rows))


def _collection(workspace_name: str, observer: str, observed: str) -> list[Any]:
    Cn = models.Collection
    return [Cn.tenant_id == models.scoped_tenant_id(), Cn.workspace_name == workspace_name,
            Cn.observer == observer, Cn.observed == observed]


async def take_slot(token: str) -> int | None:
    """One of TEMPORAL_MAX_CONCURRENT_RUNS slots for one supersede run across every deriver
    process, or None when all are held (the pass then leaves its rows to the sweep). Like the
    lease, a row value (token, until) set by a compare-and-set update, so no connection is held
    while the run waits on the LLM; renew_lease and the write renew the slot of the same token,
    and an abandoned slot expires after LEASE_SECONDS."""
    n = settings.TEMPORAL.MAX_CONCURRENT_RUNS
    async with service_db("temporal.slot") as db:
        await db.execute(text("INSERT INTO temporal_run_slots (slot) SELECT generate_series(0, :n - 1) "
                              "ON CONFLICT DO NOTHING"), {"n": n})
        got = await db.scalar(text(
            "UPDATE temporal_run_slots SET token = :t, until = extract(epoch from now()) + :s "
            "WHERE slot = (SELECT slot FROM temporal_run_slots WHERE slot < :n "
            "  AND until < extract(epoch from now()) ORDER BY slot LIMIT 1 FOR UPDATE SKIP LOCKED) "
            "RETURNING slot"), {"t": token, "s": LEASE_SECONDS, "n": n})
        await db.commit()
    return got


async def release_slot(token: str) -> None:
    async with service_db("temporal.slot") as db:
        await db.execute(text("UPDATE temporal_run_slots SET token = NULL, until = 0 WHERE token = :t"), {"t": token})
        await db.commit()


async def take_lease(workspace_name: str, observer: str, observed: str, token: str | None = None) -> str | None:
    """The collection's temporal lease (one run at a time per collection), or None when
    another worker holds a live one. A lease is a row value, not a lock: holding it keeps no
    connection open, so the LLM call runs with none. ``token``: the pass's slot token, so
    renewing the lease renews the slot too."""
    Cn = models.Collection
    token = token or uuid.uuid4().hex
    now = func.extract("epoch", func.now())
    lease = Cn.internal_metadata[LEASE_KEY]
    async with tracked_db("temporal.lease") as db:
        got = await db.scalar(
            update(Cn)
            .where(*_collection(workspace_name, observer, observed),
                   func.coalesce(lease["until"].as_float(), 0.0) < now)
            .values(internal_metadata=Cn.internal_metadata.op("||")(func.jsonb_build_object(
                LEASE_KEY, func.jsonb_build_object("token", token, "until", now + LEASE_SECONDS))))
            .returning(Cn.id)
        )
        await db.commit()
    return token if got else None


async def release_lease(workspace_name: str, observer: str, observed: str, token: str) -> None:
    Cn = models.Collection
    async with tracked_db("temporal.lease") as db:
        await db.execute(
            update(Cn)
            .where(*_collection(workspace_name, observer, observed),
                   Cn.internal_metadata[LEASE_KEY]["token"].astext == token)
            .values(internal_metadata=Cn.internal_metadata.op("-")(literal(LEASE_KEY, Text)))
        )
        await db.commit()


async def renew_lease(workspace_name: str, observer: str, observed: str, token: str) -> bool:
    """Extend the lease if it is still this token's; False when it was lost."""
    Cn = models.Collection
    now = func.extract("epoch", func.now())
    async with tracked_db("temporal.lease") as db:
        got = await db.scalar(
            update(Cn)
            .where(*_collection(workspace_name, observer, observed),
                   Cn.internal_metadata[LEASE_KEY]["token"].astext == token)
            .values(internal_metadata=Cn.internal_metadata.op("||")(func.jsonb_build_object(
                LEASE_KEY, func.jsonb_build_object("token", token, "until", now + LEASE_SECONDS))))
            .returning(Cn.id)
        )
        await db.commit()
    if got is not None and settings.TEMPORAL.MAX_CONCURRENT_RUNS:
        async with service_db("temporal.slot") as db:
            await db.execute(text("UPDATE temporal_run_slots SET until = extract(epoch from now()) + :s "
                                  "WHERE token = :t"), {"t": token, "s": LEASE_SECONDS})
            await db.commit()
    return got is not None


async def apply_temporal(workspace_name: str, *, observer: str, observed: str, lease: str) -> TemporalResult:
    """One run over the collection's oldest pending conclusions, under ``lease``
    (take_lease). Three steps, each with its own short transaction or none: read the rows and
    their candidates; the LLM call, with no connection held; write the closes and the done
    markers, after checking the lease is still this run's. Raises on database errors. An LLM
    failure counts an attempt on each row (ATTEMPTS_KEY); a row at MAX_ATTEMPTS is marked done
    without a supersede check, so it cannot stay pending for ever."""
    result = TemporalResult()
    t0 = time.perf_counter()
    D = models.Document
    C = models.ConclusionSourceMessage
    M = models.Message
    Cn = models.Collection
    tenant = models.scoped_tenant_id()
    async with tracked_db("temporal.read", read_only=True) as db:
        live = live_document_row(workspace_name, peer_pair=(observer, observed))
        cited = (
            select(func.max(M.created_at))
            .select_from(C)
            .join(M, (M.tenant_id == C.tenant_id) & (M.public_id == C.message_id))
            .where(C.tenant_id == D.tenant_id, C.conclusion_id == D.id)
            .correlate(D)
            .scalar_subquery()
        )
        base = (select(D.id, D.content, D.internal_metadata, D.created_at, D.embedding, cited, D.valid_to)
                .where(D.tenant_id == tenant, D.workspace_name == workspace_name, live, D.recorded_at.is_(None))
                .limit(PENDING_LIMIT))
        # time order; a fixed order, so ties never change the run
        ready = (await db.execute(base.where(~_waiting(D)).order_by(D.created_at, D.id))).all()
        if not ready:
            return result
        # Rows waiting after a failed run, said before the last ready row: candidates only, the
        # nearest in time first.
        waiting = (await db.execute(base.where(_waiting(D), D.created_at <= ready[-1][3])
                                    .order_by(D.created_at.desc(), D.id.desc()))).all()
        rows = [(*r, False) for r in ready] + [(*r, True) for r in waiting]
        pending: list[Pending] = []
        attempts: dict[str, int] = {}
        timeouts: dict[str, int] = {}
        for rid, content, metadata, created_at, embedding, cited_at, valid_to, is_waiting in rows:
            said = _said_at(cited_at, metadata, created_at)
            anchored, start = temporal.anchor(content, said)
            valid_from = dt.datetime.combine(start, dt.time(), dt.UTC) if start else said
            pending.append(
                Pending(rid, content, said, valid_from,
                        list(embedding) if embedding is not None else None,
                        anchored if anchored != content else None, waiting=is_waiting,
                        closed_already=valid_to is not None)
            )
            attempts[rid] = int((metadata or {}).get(ATTEMPTS_KEY) or 0)
            timeouts[rid] = int((metadata or {}).get(TIMEOUTS_KEY) or 0)
        # Earlier pending rows are candidates for later ones; ties break by id, whether a row
        # is ready or waiting.
        pending.sort(key=lambda p: (p.said_at, p.id))
        run_order = {p.id: i for i, p in enumerate(pending)}
        pending_by_id = {p.id: p for p in pending}
        old_by_id: dict[str, Old] = {}
        per_new: list[list[str]] = []
        t_read = time.perf_counter()
        if settings.TEMPORAL.SUPERSEDE_ENABLED:
            per_new = await _candidates(db, tenant, workspace_name, observer, observed, pending, old_by_id)
        result.candidates = len(old_by_id)
        result.ms_candidates = (time.perf_counter() - t_read) * 1000

    t1 = time.perf_counter()
    closes: list[tuple[Pending, Old]] = []
    # Only new facts with a candidate are judged; the rest cannot close anything.
    judged = [p for p, ids in zip(pending, per_new, strict=False) if ids and not p.waiting and not p.closed_already]
    llm_failed = False
    reason = "other"
    if old_by_id and judged:
        old_list = sorted(old_by_id.values(), key=lambda o: o.said_at)
        prompt = supersede_prompt(observed, judged, old_list)
        reasons: list[str] = []
        response = None
        for attempt in range(CALL_ATTEMPTS):
            if attempt:
                await asyncio.sleep(ATTEMPT_PAUSES_SECONDS[attempt - 1])
            if not await renew_lease(workspace_name, observer, observed, lease):
                logger.warning("temporal lease lost for %s/%s before the LLM call", observer, observed)
                result.failed = result.lease_lost = True
                return result
            try:
                response = await asyncio.wait_for(honcho_llm_call(
                    model_config=settings.DERIVER.MODEL_CONFIG,
                    prompt=prompt,
                    max_tokens=SUPERSEDE_MAX_TOKENS,
                    response_model=SupersedeOutput,
                    json_mode=True,
                    enable_retry=False,  # the attempts are here, each under its own timeout
                    trace_name="temporal_supersede",
                    telemetry=LLMTelemetryContext(
                        workspace_name=workspace_name,
                        call_purpose=CallPurpose.DERIVER_SUPERSEDE.value,
                        parent_category="representation",
                        agent_type="deriver",
                        observers=[observer],
                        observed=observed,
                    ),
                ), timeout=SUPERSEDE_ATTEMPT_TIMEOUT_SECONDS)
                if not isinstance(response.content, SupersedeOutput):
                    # honcho_llm_call raises when the text does not parse; anything else here is
                    # a contract break, not "nothing to close".
                    raise TypeError(f"supersede call returned {type(response.content).__name__}")
                break
            except Exception as e:
                response = None
                reasons.append(failure_reason(e))
                logger.warning("supersede attempt %d of %d failed (%s)", attempt + 1, CALL_ATTEMPTS, reasons[-1],
                               exc_info=True)
        if response is None:
            # A failure that repeats wins over a timeout, and a timeout over an HTTP error.
            reason = next((r for r in reasons if r in COUNTED_REASONS),
                          "timeout" if "timeout" in reasons else reasons[-1])
            logger.error("supersede call failed (%s); %d judged conclusions stay pending", reason, len(judged))
            llm_failed = True
        else:
            result.llm_calls = 1
            result.ms_llm = (time.perf_counter() - t1) * 1000
            result.input_tokens = response.input_tokens
            result.output_tokens = response.output_tokens
            for choice in response.content.closes:
                if not 1 <= choice.new <= len(judged):
                    continue
                for o in choice.old:
                    if 1 <= o <= len(old_list):
                        closes.append((judged[choice.new - 1], old_list[o - 1]))

    live = live_document_row(workspace_name, peer_pair=(observer, observed))
    async with tracked_db("temporal.write") as db:
        held = await db.scalar(
            select(Cn.id).where(*_collection(workspace_name, observer, observed),
                                Cn.internal_metadata[LEASE_KEY]["token"].astext == lease).with_for_update()
        )
        if held is None:  # the lease ran out and another worker took over: it redoes these rows
            logger.warning("temporal lease lost for %s/%s; %d rows left to its new holder", observer, observed, len(pending))
            result.failed = result.lease_lost = True
            return result
        now = func.extract("epoch", func.now())
        await db.execute(  # renew: a long backlog keeps its lease from run to run
            update(Cn).where(Cn.id == held, *_collection(workspace_name, observer, observed))
            .values(internal_metadata=Cn.internal_metadata.op("||")(func.jsonb_build_object(
                LEASE_KEY, func.jsonb_build_object("token", lease, "until", now + LEASE_SECONDS))))
        )
        if settings.TEMPORAL.MAX_CONCURRENT_RUNS:  # and the run's slot (same token)
            await db.execute(text("UPDATE temporal_run_slots SET until = extract(epoch from now()) + :s "
                                  "WHERE token = :t"), {"t": lease, "s": LEASE_SECONDS})
        pending = [p for p in pending if not p.waiting]  # candidates only: they stay pending
        if llm_failed:
            result.failed = True
            judged_ids = {p.id for p in judged}
            key, seen, cap = ((ATTEMPTS_KEY, attempts, MAX_ATTEMPTS) if reason in COUNTED_REASONS
                              else (TIMEOUTS_KEY, timeouts, MAX_TIMEOUTS) if reason == "timeout"
                              else (None, attempts, 0))
            gave_up = [p for p in judged if key is not None and seen[p.id] + 1 >= cap]
            if key is not None:
                for p in judged:
                    if p in gave_up:
                        continue
                    await db.execute(
                        update(D).where(D.tenant_id == tenant, D.workspace_name == workspace_name, D.id == p.id, live)
                        .values(internal_metadata=D.internal_metadata.op("||")(func.jsonb_build_object(
                            key, seen[p.id] + 1, NOT_BEFORE_KEY, now + RETRY_WAIT_SECONDS)))
                    )
            give_up([(p.id, seen[p.id] + 1) for p in gave_up], reason=reason,
                    workspace_name=workspace_name, observer=observer, observed=observed)
            # Rows with no candidate cannot close anything: they are done whatever the call did.
            pending = [p for p in pending if p.id not in judged_ids] + gave_up
            closes = []
        # Facts deleted or erased while the call ran: they neither close nor get closed.
        still = {r[0] for r in (await db.execute(
            select(D.id).where(D.tenant_id == tenant, D.workspace_name == workspace_name, live,
                               D.id.in_([p.id for p in pending]))
        )).all()} if pending else set()
        # closed id -> closer id, for this run's closes (the cycle backstop below)
        closer_of: dict[str, str] = {}
        for new, old in closes:
            # The OLD list is shared by the whole run, so the judge can pair a NEW row with a
            # pending row of this run it was never a candidate for: itself (dropped), or a row
            # after it in the run's order. A backwards pair swaps roles, so the later row is
            # NEW, and then the unchanged time rules below decide which of the two is closed:
            # both directions of a pair reduce to one ordered pair and one decision.
            if old.id == new.id:
                result.self_pairs += 1
                continue
            if old.id in run_order and run_order[old.id] > run_order[new.id]:
                new, old = pending_by_id[old.id], Old(new.id, new.new_content or new.content,
                                                      new.said_at, new.valid_from)
            if new.closed_by is not None or new.id not in still:
                continue
            if _closes_new(new, old):
                # The new fact is about a time before the old one was even said ("I lived
                # in Leeds three years ago" after "I live in York"), or the candidate was said
                # after the new row (it arrived later, or the row waited after a failed run):
                # the new row is the one closed, never the candidate.
                if _leads_back(closer_of, old.id, new.id):
                    result.cycles_skipped += 1
                    continue
                new.closed_by = old
                closer_of[new.id] = old.id
                continue
            if _leads_back(closer_of, new.id, old.id):
                result.cycles_skipped += 1
                continue
            old_from = _utc(old.valid_from)
            # The old fact stopped when the new one started, but never later than when
            # the peer said so (a moved appointment closes the old one now, not on the new
            # date) and never before the old fact began.
            ended = min(new.valid_from, new.said_at)
            if ended < old_from:
                ended = new.said_at
            closed = await db.execute(
                update(D)
                .where(D.tenant_id == tenant, D.workspace_name == workspace_name, D.id == old.id,
                       D.valid_to.is_(None), live)
                .values(valid_to=ended, superseded_by=new.id)
            )
            if closed.rowcount:
                result.closed += 1
                result.closes.append((old.id, new.id))
                closer_of[old.id] = new.id

        processed = 0
        for p in pending:
            if p.id not in still:
                continue
            values: dict[str, object] = {"recorded_at": p.said_at, "valid_from": p.valid_from}
            if p.new_content is not None:
                values["content"] = p.new_content
            cond = [D.tenant_id == tenant, D.workspace_name == workspace_name, D.id == p.id,
                    D.recorded_at.is_(None), live]
            older = p.closed_by
            # The older fact must still be live (locked until the commit): a new fact is never
            # closed by one deleted meanwhile. It may be closed, by a newer fact in this run or
            # before: "lived in Leeds three years ago" is history whatever replaced the older fact.
            older_ok = older is not None and await db.scalar(
                select(D.id).where(D.tenant_id == tenant, D.workspace_name == workspace_name, D.id == older.id,
                                   live).with_for_update()
            ) is not None
            if older is not None and older_ok:
                self_closed = await db.execute(update(D).where(*cond, D.valid_to.is_(None))
                                               .values(**values, valid_to=older.valid_from, superseded_by=older.id))
                if self_closed.rowcount:
                    result.closed += 1
                    result.closes.append((p.id, older.id))
                # the row is still marked done if another writer closed it meanwhile
                await db.execute(update(D).where(*cond).values(**values))
            else:
                await db.execute(update(D).where(*cond).values(**values))
            processed += 1
        await db.commit()
        result.processed = processed if not llm_failed else len(pending)
    result.ms_total = (time.perf_counter() - t0) * 1000
    if result.self_pairs or result.cycles_skipped:
        logger.warning("temporal: dropped %d self-pairs and skipped %d cycle closes for %s/%s",
                       result.self_pairs, result.cycles_skipped, observer, observed)
    logger.info(
        "temporal: %d processed, %d candidates, %d closed, %d llm calls, %.0f ms (candidates %.0f, llm %.0f)%s",
        result.processed, result.candidates, result.closed, result.llm_calls,
        result.ms_total, result.ms_candidates, result.ms_llm, " llm failed" if llm_failed else "",
    )
    return result


async def _has_pending(workspace_name: str, observer: str, observed: str) -> bool:
    D = models.Document
    async with tracked_db("temporal.pending_check", read_only=True) as db:
        return bool(await db.scalar(select(exists(select(D.id).where(
            D.tenant_id == models.scoped_tenant_id(), D.workspace_name == workspace_name,
            live_document_row(workspace_name, peer_pair=(observer, observed)), D.recorded_at.is_(None),
            ~_waiting(D))))))


async def apply_temporal_backlog(workspace_name: str, *, observer: str, observed: str) -> TemporalResult:
    """apply_temporal until no pending row is left (at most MAX_RUNS runs), summed, under the
    collection's lease. When another worker holds the lease this returns at once (``busy``,
    ``lock_wait_ms`` = the time to find that out). After a clean pass the holder looks for
    pending rows again once it has released the lease, so rows a busy worker saved meanwhile
    are taken. Each run takes a run slot (take_slot) and gives it back after the run. Every
    other way out (a failed or lost run, no free slot, MAX_RUNS used up, a crash) leaves
    pending rows to sweep_pending, which the deriver runs every few minutes."""
    total = TemporalResult()
    token = uuid.uuid4().hex  # the lease's token, and each run's slot token (renewed together)
    capped = settings.TEMPORAL.MAX_CONCURRENT_RUNS > 0
    runs = 0
    while runs < MAX_RUNS:
        t0 = time.perf_counter()
        lease = await take_lease(workspace_name, observer, observed, token)
        total.lock_wait_ms += (time.perf_counter() - t0) * 1000
        if lease is None:
            total.busy = True
            logger.info("temporal: lease busy for %s/%s, the holder takes these rows", observer, observed)
            break
        try:
            while runs < MAX_RUNS:
                # One run per slot: the slot goes back after each run, so one big backlog does
                # not keep it from the other collections.
                if capped and await take_slot(token) is None:
                    total.no_slot = True
                    logger.info("temporal: all %d run slots busy; %s/%s left pending for the sweep",
                                settings.TEMPORAL.MAX_CONCURRENT_RUNS, observer, observed)
                    break
                try:
                    r = await apply_temporal(workspace_name, observer=observer, observed=observed, lease=lease)
                finally:
                    if capped:
                        await release_slot(token)
                runs += 1
                for f in ("processed", "candidates", "closed", "llm_calls", "input_tokens", "output_tokens",
                          "self_pairs", "cycles_skipped"):
                    setattr(total, f, getattr(total, f) + getattr(r, f))
                total.closes += r.closes
                if r.failed or r.processed < PENDING_LIMIT:
                    total.failed = total.failed or r.failed
                    total.lease_lost = total.lease_lost or r.lease_lost
                    break
        finally:
            await release_lease(workspace_name, observer, observed, lease)
        if total.failed or total.no_slot or not await _has_pending(workspace_name, observer, observed):
            break
    return total


async def collections_to_sweep(limit: int = 20) -> list[tuple[str, str, str, str]]:
    """(tenant, workspace, observer, observed) of collections with a live pending row older than
    SWEEP_MIN_AGE_SECONDS that is not waiting after a failed run (NOT_BEFORE_KEY) and a free
    lease (none, or expired), the oldest pending row first.
    "Live" is live_document_row's rule (workspace, both peers and the row's session not
    deleted), so a deleted collection's rows are never picked. Uses the partial index
    ix_documents_temporal_pending."""
    async with service_db("temporal.sweep", read_only=True) as db:
        rows = await db.execute(
            text(
                "SELECT c.tenant_id, c.workspace_name, c.observer, c.observed FROM collections c "
                "JOIN LATERAL (SELECT d.created_at FROM documents d WHERE d.tenant_id = c.tenant_id "
                "  AND d.workspace_name = c.workspace_name AND d.observer = c.observer AND d.observed = c.observed "
                "  AND d.recorded_at IS NULL AND d.deleted_at IS NULL "
                "  AND d.created_at < now() - make_interval(secs => :age) "
                "  AND coalesce((d.internal_metadata ->> :nb)::float, 0) <= extract(epoch from now()) "
                "  AND (d.session_name IS NULL OR NOT EXISTS (SELECT 1 FROM sessions s "
                "       WHERE s.tenant_id = d.tenant_id AND s.workspace_name = d.workspace_name "
                "       AND s.name = d.session_name AND s.deleted_at IS NOT NULL)) "
                "  ORDER BY d.created_at LIMIT 1) p ON true "
                "WHERE coalesce((c.internal_metadata -> :k ->> 'until')::float, 0) < extract(epoch from now()) "
                "AND coalesce((c.internal_metadata -> :b ->> 'until')::float, 0) < extract(epoch from now()) "
                "AND EXISTS (SELECT 1 FROM workspaces w WHERE w.tenant_id = c.tenant_id "
                "  AND w.name = c.workspace_name AND w.deleted_at IS NULL) "
                "AND EXISTS (SELECT 1 FROM peers o WHERE o.tenant_id = c.tenant_id "
                "  AND o.workspace_name = c.workspace_name AND o.name = c.observer AND o.deleted_at IS NULL) "
                "AND EXISTS (SELECT 1 FROM peers t WHERE t.tenant_id = c.tenant_id "
                "  AND t.workspace_name = c.workspace_name AND t.name = c.observed AND t.deleted_at IS NULL) "
                "ORDER BY p.created_at LIMIT :n"
            ),
            {"k": LEASE_KEY, "b": BACKOFF_KEY, "nb": NOT_BEFORE_KEY, "age": SWEEP_MIN_AGE_SECONDS, "n": limit},
        )
        return [tuple(r) for r in rows.all()]  # type: ignore[misc]


async def _sweep_backoff(workspace_name: str, observer: str, observed: str, failed: bool) -> None:
    """After a failed sweep run, double the collection's wait (SWEEP_BACKOFF_*); after a clean
    one, clear it."""
    Cn = models.Collection
    async with tracked_db("temporal.sweep_backoff") as db:
        meta = await db.scalar(select(Cn.internal_metadata[BACKOFF_KEY]).where(*_collection(workspace_name, observer, observed)))
        if not failed:
            if meta is not None:
                await db.execute(update(Cn).where(*_collection(workspace_name, observer, observed))
                                 .values(internal_metadata=Cn.internal_metadata.op("-")(literal(BACKOFF_KEY, Text))))
                await db.commit()
            return
        prev = float((meta or {}).get("wait") or 0)
        wait = min(SWEEP_BACKOFF_MAX_SECONDS, prev * 2 if prev else SWEEP_BACKOFF_FIRST_SECONDS)
        now = func.extract("epoch", func.now())
        await db.execute(update(Cn).where(*_collection(workspace_name, observer, observed))
                         .values(internal_metadata=Cn.internal_metadata.op("||")(func.jsonb_build_object(
                             BACKOFF_KEY, func.jsonb_build_object("wait", wait, "until", now + wait)))))
        await db.commit()
    logger.warning("temporal sweep: %s/%s/%s failed; next sweep in %.0f s", workspace_name, observer, observed, wait)


async def sweep_pending(limit: int = 20) -> int:
    """Run the step for collections that nobody is running it for (see collections_to_sweep).
    Returns how many collections it ran. Each runs under its own tenant and lease."""
    ran = 0
    for tenant, ws, observer, observed in await collections_to_sweep(limit):
        token = tenant_context.set(tenant)
        try:
            failed = True
            other_worker = False
            try:
                r = await apply_temporal_backlog(ws, observer=observer, observed=observed)
                # Busy, no slot or a lost lease: another worker's run, neither a failure nor a
                # success here, so the backoff stays as it is.
                other_worker = r.busy or r.no_slot or r.lease_lost
                ran += not (r.busy or r.no_slot)
                failed = r.failed and not r.lease_lost
                logger.info("temporal sweep: %s/%s/%s %d processed%s", ws, observer, observed, r.processed,
                            " (failed)" if failed else " (no slot)" if r.no_slot else "")
            except Exception:
                logger.exception("temporal sweep failed for %s/%s/%s", ws, observer, observed)
            if not other_worker:
                try:
                    await _sweep_backoff(ws, observer, observed, failed)
                except Exception:  # one collection's error must not end the pass
                    logger.exception("temporal sweep backoff failed for %s/%s/%s", ws, observer, observed)
        finally:
            tenant_context.reset(token)
    return ran


def _like_escape(s: str) -> str:
    return s.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


async def more_work_pending(
    workspace_name: str, *, observed: str, session_name: str | None, queue_item_ids: list[int] | None
) -> bool:
    """True while representation work for `observed` that was queued after this batch waits
    for a batch that has not started: later items of this session's work unit (this worker
    takes them next), or items of another session's unit that no worker holds. That later
    batch saves its conclusions after this check and then runs the step over every pending
    row, this batch's included, so no row is stranded. A unit another worker holds does not
    count: it may have run the step already. Unknown batch ids: False (run now)."""
    if not queue_item_ids:
        return False
    Q = models.QueueItem
    A = models.ActiveQueueSession
    own = construct_work_unit_key(
        workspace_name, {"task_type": "representation", "session_name": session_name, "observed": observed}
    )
    prefix = own[: len(own) - len(f"{session_name}:{observed}")]
    suffix = f":{observed}"
    stmt = select(
        exists(
            select(Q.id).where(
                Q.processed.is_(False),
                Q.task_type == "representation",
                Q.workspace_name == workspace_name,
                Q.id > max(queue_item_ids),
                Q.work_unit_key.like(_like_escape(prefix) + "%", escape="\\"),
                func.right(Q.work_unit_key, len(suffix)) == suffix,
                or_(Q.work_unit_key == own, ~exists(select(A.id).where(A.work_unit_key == Q.work_unit_key))),
            )
        )
    )
    async with tracked_db("temporal.more_work") as db:
        return bool(await db.scalar(stmt))
