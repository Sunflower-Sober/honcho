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
them. A transaction-scoped advisory lock per collection keeps two deriver workers (two
sessions of one peer) from judging the same rows at once.
"""

from __future__ import annotations

import datetime as dt
import logging
import time
from dataclasses import dataclass, field
from inspect import cleandoc

from pydantic import BaseModel, Field
from sqlalchemy import Text, and_, cast, exists, func, literal, or_, select, text, update

from src import models
from src.config import settings
from src.crud.lifecycle import live_document_row
from src.dependencies import tracked_db
from src.llm import honcho_llm_call
from src.llm.types import LLMTelemetryContext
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


def _lock_key(workspace_name: str, observer: str, observed: str) -> str:
    return f"sam-temporal:{workspace_name}:{observer}:{observed}"


async def apply_temporal(workspace_name: str, *, observer: str, observed: str) -> TemporalResult:
    """Process the collection's pending conclusions. Raises on database errors; an LLM
    failure is logged and leaves the rows pending."""
    result = TemporalResult()
    t0 = time.perf_counter()
    D = models.Document
    C = models.ConclusionSourceMessage
    M = models.Message
    tenant = models.scoped_tenant_id()
    async with tracked_db("temporal.apply") as db:
        await db.execute(
            text("SELECT pg_advisory_xact_lock(hashtext(:k))"), {"k": _lock_key(workspace_name, observer, observed)}
        )
        live = live_document_row(workspace_name, peer_pair=(observer, observed))
        cited = (
            select(func.max(M.created_at))
            .select_from(C)
            .join(M, (M.tenant_id == C.tenant_id) & (M.public_id == C.message_id))
            .where(C.tenant_id == D.tenant_id, C.conclusion_id == D.id)
            .correlate(D)
            .scalar_subquery()
        )
        rows = (
            await db.execute(
                select(D.id, D.content, D.internal_metadata, D.created_at, D.embedding, cited)
                .where(D.tenant_id == tenant, D.workspace_name == workspace_name, live, D.recorded_at.is_(None))
                .order_by(D.created_at)
                .limit(PENDING_LIMIT)
            )
        ).all()
        if not rows:
            return result
        pending: list[Pending] = []
        for rid, content, metadata, created_at, embedding, cited_at in rows:
            said = _said_at(cited_at, metadata, created_at)
            anchored, start = temporal.anchor(content, said)
            valid_from = dt.datetime.combine(start, dt.time(), dt.UTC) if start else said
            pending.append(
                Pending(rid, content, said, valid_from,
                        list(embedding) if embedding is not None else None,
                        anchored if anchored != content else None)
            )
        pending.sort(key=lambda p: p.said_at)  # earlier pending rows are candidates for later ones
        pending_ids = [p.id for p in pending]

        old_by_id: dict[str, Old] = {}
        per_new: list[list[str]] = []
        if settings.TEMPORAL.SUPERSEDE_ENABLED:
            by_id = {p.id: p for p in pending}
            cols = (D.id, D.content, D.recorded_at, D.valid_from)

            def old_of(r) -> Old:
                q = by_id.get(r[0])  # an earlier pending row: its times come from this run
                return Old(r[0], q.new_content or q.content, q.said_at, q.valid_from) if q else \
                    Old(r[0], r[1], r[2], r[3] or r[2])

            for i, p in enumerate(pending):
                earlier = [x.id for x in pending[:i]]
                base = [
                    D.tenant_id == tenant,
                    D.workspace_name == workspace_name,
                    live,
                    D.valid_to.is_(None),
                    or_(and_(D.recorded_at.isnot(None), D.id.notin_(pending_ids)),
                        D.id.in_(earlier) if earlier else literal(False)),
                ]
                ids: list[str] = []
                if p.embedding is not None:
                    dist = D.embedding.cosine_distance(p.embedding)
                    for r in (
                        await db.execute(
                            select(*cols)
                            .where(*base, D.embedding.isnot(None), dist <= VECTOR_MAX_DISTANCE)
                            .order_by(dist + 0)
                            .limit(VECTOR_CANDIDATES)
                        )
                    ).all():
                        ids.append(r[0])
                        old_by_id.setdefault(r[0], old_of(r))
                lex_text = await db.scalar(select(cast(func.to_tsvector("english", p.content), Text)))
                lexemes = list(kw.parse_tsvector(lex_text))
                if lexemes and p.embedding is not None:
                    tsv = func.to_tsvector("english", D.content)
                    near = D.embedding.cosine_distance(p.embedding) <= KEYWORD_MAX_DISTANCE
                    tsq = func.to_tsquery("simple", " | ".join("'" + x.replace("'", "''") + "'" for x in lexemes))
                    for r in (
                        await db.execute(
                            select(*cols)
                            .where(*base, D.embedding.isnot(None), near, tsv.op("@@")(tsq))
                            .order_by(func.ts_rank(tsv, tsq).desc())
                            .limit(KEYWORD_CANDIDATES)
                        )
                    ).all():
                        if r[0] not in ids:
                            ids.append(r[0])
                        old_by_id.setdefault(r[0], old_of(r))
                per_new.append(ids)
        result.candidates = len(old_by_id)
        result.ms_candidates = (time.perf_counter() - t0) * 1000
        t1 = time.perf_counter()

        closes: list[tuple[Pending, Old]] = []
        # Only new facts with a candidate are judged; the rest cannot close anything.
        judged = [p for p, ids in zip(pending, per_new, strict=False) if ids]
        if old_by_id and judged:
            old_list = sorted(old_by_id.values(), key=lambda o: o.said_at)
            try:
                response = await honcho_llm_call(
                    model_config=settings.DERIVER.MODEL_CONFIG,
                    prompt=supersede_prompt(observed, judged, old_list),
                    max_tokens=2000,
                    response_model=SupersedeOutput,
                    json_mode=True,
                    enable_retry=True,
                    retry_attempts=3,
                    trace_name="temporal_supersede",
                    telemetry=LLMTelemetryContext(
                        workspace_name=workspace_name,
                        call_purpose=CallPurpose.DERIVER_SUPERSEDE.value,
                        parent_category="representation",
                        agent_type="deriver",
                        observers=[observer],
                        observed=observed,
                    ),
                )
            except Exception:
                logger.exception("supersede call failed; %d conclusions stay pending", len(pending))
                await db.rollback()
                return result
            result.llm_calls = 1
            result.ms_llm = (time.perf_counter() - t1) * 1000
            result.input_tokens = response.input_tokens
            result.output_tokens = response.output_tokens
            content = response.content
            if isinstance(content, SupersedeOutput):
                for choice in content.closes:
                    if not 1 <= choice.new <= len(judged):
                        continue
                    for o in choice.old:
                        if 1 <= o <= len(old_list):
                            closes.append((judged[choice.new - 1], old_list[o - 1]))

        for new, old in closes:
            if new.closed_by is not None:
                continue
            old_from = _utc(old.valid_from)
            old_said = _utc(old.said_at)
            if new.valid_from < old_from and new.valid_from < old_said:
                # The new fact is about a time before the old one was even said ("I lived
                # in Leeds three years ago" after "I live in York"): it is history already.
                new.closed_by = old
                continue
            # The old fact stopped when the new one started, but never later than when
            # the peer said so (a moved appointment closes the old one now, not on the new
            # date) and never before the old fact began.
            ended = min(new.valid_from, new.said_at)
            if ended < old_from:
                ended = new.said_at
            closed = await db.execute(
                update(D)
                .where(D.tenant_id == tenant, D.workspace_name == workspace_name, D.id == old.id,
                       D.valid_to.is_(None))
                .values(valid_to=ended, superseded_by=new.id)
            )
            if closed.rowcount:
                result.closed += 1
                result.closes.append((old.id, new.id))

        for p in pending:
            values: dict[str, object] = {"recorded_at": p.said_at, "valid_from": p.valid_from}
            if p.new_content is not None:
                values["content"] = p.new_content
            older = p.closed_by
            if older is not None:
                values["valid_to"] = older.valid_from
                values["superseded_by"] = older.id
                result.closed += 1
                result.closes.append((p.id, older.id))
            await db.execute(
                update(D).where(D.tenant_id == tenant, D.workspace_name == workspace_name, D.id == p.id).values(**values)
            )
        await db.commit()
        result.processed = len(pending)
    result.ms_total = (time.perf_counter() - t0) * 1000
    logger.info(
        "temporal: %d processed, %d candidates, %d closed, %d llm calls, %.0f ms (candidates %.0f, llm %.0f)",
        result.processed, result.candidates, result.closed, result.llm_calls,
        result.ms_total, result.ms_candidates, result.ms_llm,
    )
    return result


async def apply_temporal_backlog(workspace_name: str, *, observer: str, observed: str) -> TemporalResult:
    """apply_temporal until no pending row is left (at most MAX_RUNS calls), summed."""
    total = TemporalResult()
    for _ in range(MAX_RUNS):
        r = await apply_temporal(workspace_name, observer=observer, observed=observed)
        for f in ("processed", "candidates", "closed", "llm_calls", "input_tokens", "output_tokens"):
            setattr(total, f, getattr(total, f) + getattr(r, f))
        total.closes += r.closes
        if r.processed < PENDING_LIMIT:
            break
    return total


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
