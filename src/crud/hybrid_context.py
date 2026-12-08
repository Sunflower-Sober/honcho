"""Hybrid, time-aware peer context (our fork).

Upstream peer context returns vector top-k plus recent and most-derived conclusions, sorted
by time. This replaces that for ``retrieval=hybrid``:

- two corpora: the peer's conclusions (facts) and the peer's own older messages (minus the
  client's recent window, which it already shows);
- three rankers per corpus: exact cosine (the stored text-embedding-3-small vectors), BM25
  over Postgres full text, and trigram fuzzy matching for query words the corpus does not
  contain (a misspelt name); facts also get a recency list at half weight, because a coach
  needs the latest state even when the message does not name it;
- reciprocal rank fusion per corpus; a superseded fact counts half unless the query asks
  about the past; a superseded fact that is kept pulls in the fact that replaced it;
- facts and messages merge on fused score (messages at 0.7: a fact is denser per token);
- items are taken in rank order while they fit ``max_tokens`` (a message is skipped when
  a kept fact cites it: the same information twice wastes the budget), then rendered in sections
  in time order, each line dated and aged relative to ``reference_time``.

No LLM call. A handful of SQL statements, all scoped to one peer pair. Vector distances are exact
over the peer's rows (``+ 0`` keeps Postgres off the shared HNSW index, which under a selective
filter can return fewer rows than asked); the scan covers only one person's rows.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import logging
import time
from dataclasses import dataclass
from typing import Any

from sqlalchemy import Text, cast, func, literal, or_, select, text, true
from sqlalchemy.ext.asyncio import AsyncSession

from src import models
from src.config import settings
from src.crud.lifecycle import live_document_row, live_message_row
from src.db import api_max_overflow, api_pool_size
from src.exceptions import SearchTimeoutError, ValidationException
from src.utils import keyword as kw
from src.utils import temporal
from src.utils.search import BoundedSession, search_db, search_time_left_ms
from src.utils.temporal import asks_about_past

logger = logging.getLogger(__name__)


def cast_session(db: Any) -> AsyncSession:
    """A BoundedSession where the helpers take an AsyncSession (it has their two methods)."""
    return db

VECTOR_TOP = 50  # per corpus; RRF barely moves past rank 50 (1/110 vs 1/61)
KEYWORD_CAP = 1000  # OR-matches read for BM25; df is exact below this
FUZZY_TOP = 10
RECENT_FACTS = 10
# Fusion weights. The query is a whole chat message, so most of its words are incidental:
# the embedding says what it is about, the words only add evidence when they are rare
# (a name, a drug, a place). Vector counts fully; keyword lists half; recency a quarter, so
# "what is new" fills spare room instead of pushing out related facts.
VECTOR_WEIGHT = 1.0
KEYWORD_WEIGHT = 0.5
RECENT_WEIGHT = 0.25
# BM25 corpus statistics (row count, mean document length in lexemes) per peer corpus. Computing
# them reads and parses every row of the corpus, while they drift slowly and BM25 only needs them
# roughly; so they are kept per process for a while. The key leaves out the per-call time bounds:
# the stats of the whole corpus stand in for the bounded one.
CORPUS_STATS_TTL_S = 600.0
CORPUS_STATS_MAX = 20_000
_corpus_stats: dict[tuple[Any, ...], tuple[float, int, float]] = {}
# A doc enters the BM25 list only when its score is at least this share of the best one.
# RRF throws scores away and keeps ranks, so without the cut a doc that shares one common
# word with the query ranks just behind one that names the same person.
BM25_RELATIVE_MIN = 0.5
BM25_TOP = 20
FUZZY_MIN_SIMILARITY = 0.6  # pg_trgm's own default word_similarity_threshold
MESSAGE_WEIGHT = 0.7
SUPERSEDED_WEIGHT = 0.5
MESSAGE_SNIPPET_CHARS = 320


@dataclass
class Item:
    kind: str  # "fact" | "message"
    id: str
    text: str
    said_at: dt.datetime
    score: float = 0.0
    valid_to: dt.datetime | None = None
    superseded_by: str | None = None
    cited_by: frozenset[str] = frozenset()  # messages: facts that cite this message
    valid_from: dt.datetime | None = None


@dataclass(frozen=True)
class TimeTuning:
    """How recall shows time. Default: all three on; a request's recall_tuning can turn each one
    off, and all off (OFF) renders no date notes. Facts stored before the deriver wrote years carry
    no year, so few lines get a date note.

    - ``latest_label``: "Latest known facts" in place of "Current facts", which no store can
      promise; each line already shows its age.
    - ``plan_clock``: a fact whose date was still ahead when it was said (a plan) and has
      passed at the reference time goes to its own section, "outcome unknown", so the reader
      asks how it went instead of treating it as upcoming.
    - ``event_days``: a fact whose date differs from the day it was said shows that date and
      how many days ago it was (the reader gets the number, not two dates to subtract).
    - ``no_history_cue``: closed facts always count half; the word list (``asks_about_past``)
      fires on common words such as "before" and "ago".
    """

    latest_label: bool = True
    plan_clock: bool = True
    event_days: bool = True
    no_history_cue: bool = False

    @classmethod
    def parse(cls, raw: dict[str, Any] | None) -> TimeTuning:
        """Known keys with a true or false value ("false", 0 and "off" are false). An unknown
        key is a 400 naming it, so a knob meant for another branch fails loudly; a value that
        is not a flag is logged and the key keeps its default."""
        unknown = sorted(set(raw or {}) - set(cls.__dataclass_fields__))
        if unknown:
            raise ValidationException(f"unknown recall_tuning keys: {unknown}", status_code=400)
        values: dict[str, bool] = {}
        for k, v in (raw or {}).items():
            flag = _flag(v)
            if flag is None:
                logger.warning("Ignoring recall_tuning %s=%r", k, v)
                continue
            values[k] = flag
        return cls(**values)


def _flag(v: Any) -> bool | None:
    if isinstance(v, bool):
        return v
    if isinstance(v, int | float):
        return bool(v)
    if isinstance(v, str):
        return {"true": True, "1": True, "yes": True, "on": True,
                "false": False, "0": False, "no": False, "off": False}.get(v.strip().lower())
    return None


NO_TUNING = TimeTuning()  # the default rendering
OFF = TimeTuning(latest_label=False, plan_clock=False, event_days=False, no_history_cue=False)


def approx_tokens(text_: str) -> int:
    """chars / 4, rounded up: the rule memory clients that cut by budget use."""
    return (len(text_) + 3) // 4


def _tsquery_or(lexemes: list[str]) -> str:
    return " | ".join("'" + lx.replace("'", "''") + "'" for lx in lexemes)


def _aware(t: dt.datetime | None) -> dt.datetime | None:
    if t is None:
        return None
    return t if t.tzinfo else t.replace(tzinfo=dt.UTC)


def zone_known(ref: dt.datetime) -> bool:
    """Whether ``ref`` carries the user's own UTC offset. The fork stores no time zone, so the
    caller's ``reference_time`` offset is the only source; UTC (or none) reads as unknown."""
    off = ref.utcoffset()
    return off is not None and off != dt.timedelta(0)


def local_day(t: dt.datetime, ref: dt.datetime) -> dt.date:
    """The calendar day of ``t`` in ``ref``'s zone (the user's, when the caller sent it)."""
    return t.astimezone(ref.tzinfo).date()


def age(then: dt.datetime, ref: dt.datetime) -> str:
    days = (ref.date() - local_day(then, ref)).days
    if days < 0:
        return "ahead"
    if days == 0:
        return "today"
    if days == 1:
        return "yesterday"
    if days < 31:  # exact days while they still matter ("16 days sober")
        return f"{days} days ago"
    if days < 60:
        return f"{days // 7} weeks ago"
    if days < 730:
        return f"{round(days / 30.44)} months ago"
    return f"{round(days / 365.25)} years ago"


def strong_keyword_order(scores: dict[str, float]) -> list[str]:
    """BM25 ids, best first, keeping only docs close to the best score (BM25_RELATIVE_MIN)."""
    if not scores:
        return []
    best = max(scores.values())
    return [k for k in kw.ranked(scores) if scores[k] >= BM25_RELATIVE_MIN * best][:BM25_TOP]


def fuse(
    vector: list[str],
    bm25: dict[str, float],
    fuzzy: list[str],
    recent: list[str] | None = None,
) -> dict[str, float]:
    """RRF of one corpus's lists with the weights above."""
    lists = [vector, strong_keyword_order(bm25), fuzzy]
    weights = [VECTOR_WEIGHT, KEYWORD_WEIGHT, KEYWORD_WEIGHT]
    if recent is not None:
        lists.append(recent)
        weights.append(RECENT_WEIGHT)
    return kw.rrf(lists, weights)


async def _lexemes(db: AsyncSession, query: str, words: list[str]) -> tuple[list[str], dict[str, str]]:
    q_tsv = await db.scalar(select(cast(func.to_tsvector("english", query), Text)))
    lexemes = list(kw.parse_tsvector(q_tsv))
    word_lex: dict[str, str] = {}
    if words:
        rows = await db.execute(
            text(
                "SELECT w, strip(to_tsvector('english', w))::text "
                "FROM unnest(CAST(:words AS text[])) AS w"
            ),
            {"words": words},
        )
        for w, tsv in rows.all():
            lx = list(kw.parse_tsvector(tsv))
            word_lex[w] = lx[0] if lx else ""
    return lexemes, word_lex


async def _keyword_ranks(
    db: AsyncSession,
    id_col: Any,
    content_col: Any,
    where: list[Any],
    lexemes: list[str],
    word_lex: dict[str, str],
    stats_key: tuple[Any, ...] | None = None,
) -> tuple[dict[str, float], list[str]]:
    """(BM25 scores, fuzzy order) of ids for one corpus. ``stats_key`` names the corpus
    for the cached BM25 statistics; None computes them on every call."""
    scores: dict[str, float] = {}
    doc_freq: dict[str, int] = {}
    tsv = func.to_tsvector("english", content_col)
    if lexemes:
        tsq = func.to_tsquery("simple", _tsquery_or(lexemes))
        rows = (
            await db.execute(
                select(id_col, cast(tsv, Text))
                .where(*where, tsv.op("@@")(tsq))
                .order_by(func.ts_rank(tsv, tsq).desc())
                .limit(KEYWORD_CAP)
            )
        ).all()
        docs = {str(r[0]): kw.parse_tsvector(r[1]) for r in rows}
        for tf in docs.values():
            for lx in lexemes:
                if lx in tf:
                    doc_freq[lx] = doc_freq.get(lx, 0) + 1
        if docs:
            # The corpus holds at least the docs just read; a cached count below that
            # (the corpus grew inside the TTL) would turn idf negative, so it is
            # read again, avgdl with it.
            n, avgdl = await _corpus_stats_for(
                db, stats_key, tsv, where, at_least=max(len(docs), *doc_freq.values(), 0)
            )
            scores = kw.bm25_scores(
                lexemes, docs, corpus_size=n, avg_doc_len=avgdl, doc_freq=doc_freq
            )
    fuzzy_best: dict[str, float] = {}
    for word in kw.fuzzy_candidates(word_lex, doc_freq):
        sim = func.word_similarity(literal(word), content_col)
        rows = (
            await db.execute(
                select(id_col, sim)
                .where(*where, literal(word).op("<%")(content_col), sim >= FUZZY_MIN_SIMILARITY)
                .order_by(sim.desc())
                .limit(FUZZY_TOP)
            )
        ).all()
        for rid, s in rows:
            key = str(rid)
            fuzzy_best[key] = max(fuzzy_best.get(key, 0.0), float(s))
    return scores, kw.ranked(fuzzy_best)


async def _corpus_stats_for(
    db: AsyncSession,
    key: tuple[Any, ...] | None,
    tsv: Any,
    where: list[Any],
    *,
    at_least: int = 0,
) -> tuple[int, float]:
    """(row count, mean lexemes per row) of a corpus, cached per process by ``key``.
    A cached count below ``at_least`` (rows the caller has just seen) is stale: the
    corpus grew, so both stats are read again. Within the TTL, avgdl can lag growth
    that keeps the count above ``at_least``; it only scales BM25's length
    normalisation, so a lag moves scores a little and never drops a match."""
    now = time.monotonic()
    if key is not None:
        hit = _corpus_stats.get(key)
        if hit is not None and now - hit[0] < CORPUS_STATS_TTL_S and hit[1] >= at_least:
            return hit[1], hit[2]
    n, avgdl = (
        await db.execute(select(func.count(), func.avg(func.length(tsv))).where(*where))
    ).one()
    # Rows deleted between the caller's read and this one can leave the count below
    # what the caller saw; idf needs n >= every df.
    n, avgdl = max(int(n or 0), at_least), float(avgdl or 1.0)
    if key is not None:
        if len(_corpus_stats) >= CORPUS_STATS_MAX:
            _corpus_stats.clear()
        _corpus_stats[key] = (now, n, avgdl)
    return n, avgdl


async def _reference_time(db: AsyncSession, workspace_name: str, observed: str) -> dt.datetime:
    newest = await db.scalar(
        select(func.max(models.Message.created_at)).where(
            models.Message.tenant_id == models.scoped_tenant_id(),
            models.Message.workspace_name == workspace_name,
            models.Message.peer_name == observed,
            models.Message.deleted_at.is_(None),
        )
    )
    return _aware(newest) or dt.datetime.now(dt.UTC)


async def _recent_cutoff(
    db: AsyncSession, workspace_name: str, observed: str, ref: dt.datetime, skip: int
) -> dt.datetime | None:
    """Time of the ``skip``-th newest message (any author) in the peer's sessions at
    ``ref``: messages from then on are the client's recent window.

    Each of the peer's sessions gives its own newest ``skip`` messages from
    ix_messages_session_created (a lateral join), and the ``skip``-th newest of those is the cutoff.
    Ordering the workspace's rows by created_at directly made Postgres walk the global
    ix_messages_created_at index and filter by workspace afterwards: a workspace with fewer than
    ``skip`` messages then read the whole table. The sessions come from the sessions table with an
    EXISTS on the peer's messages, so a long-lived user costs one index probe per session, not one
    row per message."""
    if skip <= 0:
        return None
    M, S = models.Message, models.Session
    tenant = models.scoped_tenant_id()
    authored = (
        select(M.id)
        .where(
            M.tenant_id == tenant,
            M.workspace_name == workspace_name,
            M.peer_name == observed,
            M.session_name == S.name,
        )
        .exists()
    )
    sessions = (
        select(S.name.label("session_name"))
        .where(S.tenant_id == tenant, S.workspace_name == workspace_name, authored)
        .subquery()
    )
    newest = (
        select(M.created_at)
        .where(
            M.tenant_id == tenant,
            M.workspace_name == workspace_name,
            M.session_name == sessions.c.session_name,
            M.created_at <= ref,
            M.deleted_at.is_(None),
        )
        .order_by(M.created_at.desc())
        .limit(skip)
        .lateral()
    )
    return _aware(
        await db.scalar(
            select(newest.c.created_at)
            .select_from(sessions.join(newest, true()))
            .order_by(newest.c.created_at.desc())
            .offset(skip - 1)
            .limit(1)
        )
    )


def fact_said_at(D: Any = models.Document) -> Any:
    """SQL: when the peer said the fact. ``recorded_at`` once supersede has run. Before that
    (``recorded_at`` NULL, waiting for a run slot or the sweep) the time of the newest message it
    cites, which is what supersede will set (temporal_facts._said_at); only a fact with no cited
    message falls back to ``created_at``. With ``created_at`` alone, a fact waiting after a bulk
    ingest showed the ingest date and sorted as the newest fact."""
    C, M = models.ConclusionSourceMessage, models.Message
    cited = (
        select(func.max(M.created_at))
        .select_from(C)
        .join(M, (M.tenant_id == C.tenant_id) & (M.public_id == C.message_id))
        .where(C.tenant_id == D.tenant_id, C.conclusion_id == D.id)
        .correlate(D)
        .scalar_subquery()
    )
    return func.coalesce(D.recorded_at, cited, D.created_at)


async def _fact_candidates(
    db: AsyncSession,
    workspace_name: str,
    observer: str,
    observed: str,
    query: str,
    embedding: list[float] | None,
    ref: dt.datetime,
    lexemes: list[str],
    word_lex: dict[str, str],
) -> dict[str, float]:
    D = models.Document
    said = fact_said_at(D)
    where = [
        D.tenant_id == models.scoped_tenant_id(),
        D.workspace_name == workspace_name,
        live_document_row(workspace_name, peer_pair=(observer, observed)),
        or_(D.recorded_at.is_(None), D.recorded_at <= ref),
    ]
    vector: list[str] = []
    if embedding is not None:
        dist = D.embedding.cosine_distance(embedding)
        rows = await db.execute(
            select(D.id).where(*where, D.embedding.isnot(None)).order_by(dist + 0).limit(VECTOR_TOP)
        )
        vector = [str(r[0]) for r in rows.all()]
    bm25, fuzzy_order = await _keyword_ranks(
        db, D.id, D.content, where, lexemes, word_lex,
        stats_key=("facts", models.scoped_tenant_id(), workspace_name, observer, observed),
    )
    rows = await db.execute(select(D.id).where(*where).order_by(said.desc()).limit(RECENT_FACTS))
    return fuse(vector, bm25, fuzzy_order, [str(r[0]) for r in rows.all()])


async def _message_candidates(
    db: AsyncSession,
    workspace_name: str,
    observed: str,
    embedding: list[float] | None,
    ref: dt.datetime,
    cutoff: dt.datetime | None,
    lexemes: list[str],
    word_lex: dict[str, str],
) -> dict[str, float]:
    M = models.Message
    before = cutoff if cutoff is not None else ref + dt.timedelta(microseconds=1)
    where = [
        M.tenant_id == models.scoped_tenant_id(),
        M.workspace_name == workspace_name,
        M.peer_name == observed,
        live_message_row(),
        M.created_at < before,
    ]
    vector: list[str] = []
    if embedding is not None:
        E = models.MessageEmbedding
        dist = E.embedding.cosine_distance(embedding)
        rows = await db.execute(
            select(E.message_id)
            .join(M, (M.tenant_id == E.tenant_id) & (M.public_id == E.message_id))
            # The embedding side is filtered to the peer too: with only the join
            # condition, Postgres read every message embedding in the database
            # (a seq scan, then a hash join), so each recall's cost grew with the
            # whole table instead of with this person's messages.
            .where(
                *where,
                E.embedding.isnot(None),
                E.tenant_id == models.scoped_tenant_id(),
                E.workspace_name == workspace_name,
                E.peer_name == observed,
            )
            .order_by(dist + 0)
            .limit(VECTOR_TOP * 2)
        )
        vector = list(dict.fromkeys(str(r[0]) for r in rows.all()))[:VECTOR_TOP]
    bm25, fuzzy_order = await _keyword_ranks(
        db, M.public_id, M.content, where, lexemes, word_lex,
        stats_key=("messages", models.scoped_tenant_id(), workspace_name, observed),
    )
    return fuse(vector, bm25, fuzzy_order)


# Recalls of this process that hold a second connection now (the message side).
_second_connections = 0


def _second_connection_cap() -> int:
    """How many recalls of this process may hold a second connection at once: a quarter of
    the pool (7 of the default 30).

    Without a cap, 16 recalls at once asked for 32 connections of 30, and recalls failed on the
    pool's 5 s wait. With the cap the API's 20 requests at once use 27 at most. No pool (POOL_CLASS
    null): no cap."""
    if settings.DB.POOL_CLASS == "null":
        return 1_000_000
    return (api_pool_size() + api_max_overflow()) // 4


def _take_second_connection() -> bool:
    """Count one more second connection if the cap allows it. False: read both sides on the
    first connection, one after the other. Pair with ``_free_second_connection``."""
    global _second_connections
    if _second_connections >= _second_connection_cap():
        return False
    _second_connections += 1
    return True


def _free_second_connection(_task: object = None) -> None:
    global _second_connections
    _second_connections -= 1


async def _message_side(
    budget_ms: int | None,
    workspace_name: str,
    observed: str,
    embedding: list[float] | None,
    ref: dt.datetime,
    skip: int,
    lexemes: list[str],
    word_lex: dict[str, str],
) -> dict[str, float]:
    """The recent-window cutoff and the message candidates on their own connection.
    ``budget_ms`` is the time the recall has left (None: the timeout is disabled)."""
    if budget_ms is not None and budget_ms <= 0:
        raise SearchTimeoutError()
    async with search_db("peers.context.hybrid.messages", budget_ms=budget_ms or 0) as raw_db:
        db = cast_session(BoundedSession(raw_db))
        cutoff = await _recent_cutoff(db, workspace_name, observed, ref, skip)
        return await _message_candidates(db, workspace_name, observed, embedding, ref, cutoff, lexemes, word_lex)


async def hybrid_peer_context(
    workspace_name: str,
    *,
    observer: str,
    observed: str,
    query: str,
    embedding: list[float] | None,
    reference_time: dt.datetime | None = None,
    max_tokens: int | None = None,
    skip_recent_messages: int | None = None,
    tuning: dict[str, Any] | None = None,
) -> str:
    """The rendered memories for ``query``: see the module docstring."""
    tt = TimeTuning.parse(tuning)
    budget = max_tokens or settings.TEMPORAL.DEFAULT_MAX_TOKENS
    skip = settings.TEMPORAL.SKIP_RECENT_MESSAGES if skip_recent_messages is None else skip_recent_messages
    past = False if tt.no_history_cue else asks_about_past(query)
    # One time budget for the whole recall (TEMPORAL.CONTEXT_TIMEOUT_MS), enforced by
    # Postgres: every statement is capped at the time the recall has left. A recall the
    # caller has given up on then stops and gives its pooled connection back, instead of
    # running on under load (SearchTimeoutError, 504).
    async with search_db("peers.context.hybrid", budget_ms=settings.TEMPORAL.CONTEXT_TIMEOUT_MS) as raw_db:
        db = cast_session(BoundedSession(raw_db))
        ref = _aware(reference_time) or await _reference_time(db, workspace_name, observed)
        words = kw.query_words(query)
        lexemes, word_lex = await _lexemes(db, query, words)
        # The message side does not depend on the fact side, so it runs at the same time on a
        # second connection with the time this recall has left. Both sides read all of the
        # person's rows and stored vectors; when those pages are not in memory the reads are
        # most of a slow recall, and two connections read them side by side. Same statements,
        # same results. TEMPORAL_CONTEXT_PARALLEL=false runs them one after the other, and so
        # does a recall that finds the second connections all taken (_second_connection_cap).
        message_side = None
        if settings.TEMPORAL.CONTEXT_PARALLEL and _take_second_connection():
            message_side = asyncio.create_task(
                _message_side(
                    search_time_left_ms(raw_db), workspace_name, observed, embedding, ref, skip, lexemes, word_lex
                )
            )
            # A done callback runs however the task ends, also when it is cancelled before it starts.
            message_side.add_done_callback(_free_second_connection)
        try:
            fact_scores = await _fact_candidates(
                db, workspace_name, observer, observed, query, embedding, ref, lexemes, word_lex
            )
            if message_side is not None:
                msg_scores = await message_side
            else:
                cutoff = await _recent_cutoff(db, workspace_name, observed, ref, skip)
                msg_scores = await _message_candidates(
                    db, workspace_name, observed, embedding, ref, cutoff, lexemes, word_lex
                )
        except BaseException:
            if message_side is not None and not message_side.done():
                message_side.cancel()
                await asyncio.gather(message_side, return_exceptions=True)
            raise

        D = models.Document
        fact_ids = kw.ranked(fact_scores)[:150]
        facts: dict[str, Item] = {}
        if fact_ids:
            rows = await db.execute(
                select(D.id, D.content, fact_said_at(D), D.valid_to, D.superseded_by, D.valid_from).where(
                    D.tenant_id == models.scoped_tenant_id(), D.workspace_name == workspace_name, D.id.in_(fact_ids)
                )
            )
            for rid, content, said_at, valid_to, sup, valid_from in rows.all():
                facts[rid] = Item("fact", rid, content, _aware(said_at), fact_scores[rid],
                                  _aware(valid_to), sup, valid_from=_aware(valid_from))
            # A superseded fact is shown with its successor, so the reader sees what replaced it.
            missing = [f.superseded_by for f in facts.values() if f.superseded_by and f.superseded_by not in facts]
            if missing:
                rows = await db.execute(
                    select(D.id, D.content, fact_said_at(D), D.valid_to, D.superseded_by, D.valid_from).where(
                        D.tenant_id == models.scoped_tenant_id(), D.workspace_name == workspace_name,
                        D.id.in_(missing), D.deleted_at.is_(None),
                    )
                )
                for rid, content, said_at, valid_to, sup, valid_from in rows.all():
                    facts[rid] = Item("fact", rid, content, _aware(said_at), 0.0,
                                      _aware(valid_to), sup, valid_from=_aware(valid_from))

        M = models.Message
        msg_ids = kw.ranked(msg_scores)[:100]
        messages: dict[str, Item] = {}
        if msg_ids:
            rows = await db.execute(
                select(M.public_id, M.content, M.created_at).where(
                    M.tenant_id == models.scoped_tenant_id(), M.workspace_name == workspace_name, M.public_id.in_(msg_ids)
                )
            )
            for pid, content, created_at in rows.all():
                messages[pid] = Item("message", pid, kw.snippet(content, words, MESSAGE_SNIPPET_CHARS),
                                     _aware(created_at), msg_scores[pid] * MESSAGE_WEIGHT)
            C = models.ConclusionSourceMessage
            cites: dict[str, set[str]] = {}
            for conclusion_id, message_id in (
                await db.execute(
                    select(C.conclusion_id, C.message_id).where(
                        C.tenant_id == models.scoped_tenant_id(), C.message_id.in_(list(messages))
                    )
                )
            ).all():
                cites.setdefault(message_id, set()).add(conclusion_id)
            for pid, ids in cites.items():
                messages[pid].cited_by = frozenset(ids)

    for f in facts.values():
        if f.valid_to is not None and not past:
            f.score *= SUPERSEDED_WEIGHT
    chosen = select_items(list(facts.values()), list(messages.values()), budget, ref, observed, tt)
    return render_within(chosen, ref, observed, tt, budget)


def _span(item: Item, ref: dt.datetime) -> temporal.Span | None:
    """The span a fact is about (``temporal.time_span``), from its text and the day it was
    said in the user's zone. The stored ``valid_from`` is the write-time resolver's one day in
    UTC terms: it stays for supersede and is not used here."""
    if item.kind != "fact":
        return None
    return temporal.time_span(item.text, local_day(item.said_at, ref))


def _today(ref: dt.datetime) -> dt.date:
    """The last day sure to have passed for the user at ``ref``: today in their zone when the
    caller sent it, else the UTC day before, since their day may still be the UTC day before."""
    return ref.date() if zone_known(ref) else ref.date() - dt.timedelta(days=1)


def _is_plan(span: temporal.Span | None, item: Item, ref: dt.datetime) -> bool:
    return (span is not None and span.precision != "since"
            and span.start > local_day(item.said_at, ref))


def _is_passed_plan(item: Item, ref: dt.datetime) -> bool:
    """A current fact whose span was ahead when it was said and has ENDED at ``ref``: a plan
    for today, or for this month while the month runs, may still happen."""
    span = _span(item, ref)
    return item.valid_to is None and _is_plan(span, item, ref) and span is not None and span.end < _today(ref)


def _days(n: int) -> str:
    return f"{n} day" if n == 1 else f"{n} days"


def _label(span: temporal.Span) -> str:
    if span.precision == "week":
        return f"the week of {span.start.isoformat()}"
    if span.precision == "month":
        return span.start.strftime("%B %Y")
    if span.precision == "year":
        return str(span.start.year)
    if span.precision == "approximate":
        if span.vague:  # no invented day: "a few days before 30 Dec 2026"
            said = span.end + dt.timedelta(days=1)
            return f"{span.vague} days before {said.day} {said.strftime('%b %Y')}"
        if span.unit == "year":
            return f"around {span.start.year}"
        if span.unit == "month":
            return f"around {span.start.strftime('%B %Y')}"
        if span.unit == "week":
            monday = span.start - dt.timedelta(days=span.start.weekday())
            return f"around the week of {monday.isoformat()}"
        return f"around {span.start.isoformat()}"
    return span.start.isoformat()


def _note(item: Item, ref: dt.datetime, tt: TimeTuning) -> str:
    """The time note after a current fact. Exact-day wording (a day count) only for a day."""
    span = _span(item, ref)
    if span is None:
        return ""
    said = local_day(item.said_at, ref)
    if span.precision == "since":
        return f" (as of {said.isoformat()})" if tt.event_days else ""
    day = span.precision == "day"
    if _is_plan(span, item, ref):
        if not tt.plan_clock:
            return ""
        if span.end < _today(ref):
            ago = f", {_days((ref.date() - span.end).days)} ago" if day else ""
            return f" (planned for {_label(span)}{ago}; outcome unknown)"
        if day and span.start > ref.date():
            return f" (planned for {_label(span)}, in {_days((span.start - ref.date()).days)})"
        return "" if day else f" (planned for {_label(span)})"
    if tt.event_days and span.end < said:
        if day:
            return f" (on {_label(span)}, {_days((ref.date() - span.start).days)} ago)"
        return f" ({_label(span)})" if span.precision == "approximate" else f" (in {_label(span)})"
    return ""


def _line(item: Item, ref: dt.datetime, tt: TimeTuning = NO_TUNING) -> str:
    d = local_day(item.said_at, ref).isoformat()
    if item.kind == "message":
        return f'- [{d}, {age(item.said_at, ref)}] "{item.text}"'
    if item.valid_to is not None:
        return f"- [{d} to {local_day(item.valid_to, ref).isoformat()}] {item.text}"
    when = _note(item, ref, tt) if (tt.plan_clock or tt.event_days) else ""
    return f"- [{d}, {age(item.said_at, ref)}] {item.text}{when}"


SECTIONS = (
    ("current", "Current facts (date said):"),
    ("passed", "Plans whose date has passed, outcome unknown (date said):"),
    ("earlier", "Earlier facts, no longer current (date said to date replaced):"),
    ("message", "Past messages from {peer}:"),
)
LATEST_HEADING = "Latest known facts, not confirmed since (date said, how long ago):"


SECTION_HEADINGS = dict(SECTIONS)


def _heading(key: str, tt: TimeTuning = NO_TUNING) -> str:
    return LATEST_HEADING if key == "current" and tt.latest_label else SECTION_HEADINGS[key]


def _section(item: Item, ref: dt.datetime | None = None, tt: TimeTuning = NO_TUNING) -> str:
    if item.kind == "message":
        return "message"
    if item.valid_to is not None:
        return "earlier"
    if tt.plan_clock and ref is not None and _is_passed_plan(item, ref):
        return "passed"
    return "current"


def select_items(
    facts: list[Item], messages: list[Item], budget: int, ref: dt.datetime, peer: str = "",
    tt: TimeTuning = NO_TUNING,
) -> list[Item]:
    """Items in fused-score order while they fit ``budget`` tokens (section headings
    counted, chars / 4 over the whole text). A kept superseded fact brings its successor
    along when that fits. Items are costed as OFF renders them (bare text, no time notes), so
    the time notes never change which items are kept (render_within then holds the text to
    the budget). ``tt`` is accepted for callers and not used."""
    del tt
    by_id = {f.id: f for f in facts}
    pool = sorted([*facts, *messages], key=lambda i: -i.score)
    chosen: list[Item] = []
    chosen_ids: set[str] = set()
    sections: set[str] = set()
    used = 0  # characters, newlines included

    def cost(it: Item) -> int:
        """Characters this item adds to the rendered text, its heading included."""
        sec = _section(it, ref, OFF)
        head = 0 if sec in sections else len(_heading(sec, OFF).format(peer=peer)) + 1
        return head + len(_line(it, ref, OFF)) + 1

    def take(it: Item) -> bool:
        nonlocal used
        if it.id in chosen_ids:
            return False
        if it.cited_by & chosen_ids:
            # A kept fact already says what this message says; the budget is better
            # spent on something new.
            return False
        c = cost(it)
        if approx_tokens("x" * (used + c - 1)) > budget:
            return False
        used += c
        chosen.append(it)
        chosen_ids.add(it.id)
        sections.add(_section(it, ref, OFF))
        return True

    for it in pool:
        if it.score <= 0:
            continue
        if take(it) and it.superseded_by and it.superseded_by in by_id:
            take(by_id[it.superseded_by])
    return chosen


def render(items: list[Item], ref: dt.datetime, peer: str, tt: TimeTuning = NO_TUNING,
           bare: frozenset[str] = frozenset()) -> str:
    """Items in sections. An item in ``bare`` renders as OFF does: no time note, and in the
    section OFF puts it in."""
    def mode(i: Item) -> TimeTuning:
        return OFF if i.id in bare else tt

    out: list[str] = []
    for key, _ in SECTIONS:
        group = sorted((i for i in items if _section(i, ref, mode(i)) == key), key=lambda i: i.said_at)
        if not group:
            continue
        out.append(_heading(key, tt).format(peer=peer))
        out.extend(_line(i, ref, mode(i)) for i in group)
    return "\n".join(out)


def render_within(items: list[Item], ref: dt.datetime, peer: str, tt: TimeTuning, budget: int) -> str:
    """``render``, held to ``budget`` tokens: select_items chose ``items`` at their OFF cost, so
    the time notes can push the text over. Notes are dropped from the lowest-ranked lines first
    until it fits; with every line bare and still over (the longer heading), OFF's rendering,
    which fits by construction, is returned. The set of items never changes."""
    text = render(items, ref, peer, tt)
    if approx_tokens(text) <= budget:
        return text
    bare: set[str] = set()
    for it in sorted(items, key=lambda i: (i.score, i.id)):
        if _line(it, ref, tt) == _line(it, ref, OFF) and _section(it, ref, tt) == _section(it, ref, OFF):
            continue
        bare.add(it.id)
        text = render(items, ref, peer, tt, frozenset(bare))
        if approx_tokens(text) <= budget:
            return text
    return render(items, ref, peer, OFF)
