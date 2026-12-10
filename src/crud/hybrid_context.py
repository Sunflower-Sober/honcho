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

With no query the candidates are the live facts ranked by RRF of most derived and most recent, plus
the peer's newest messages, through the same weights, selection and rendering. No embedding call.

No LLM call. A handful of SQL statements, all scoped to one peer pair. Every ranked list breaks ties
on id, so the same store and query give the same recall every time. Vector distances are exact over
the peer's rows (``+ 0`` keeps Postgres off the shared HNSW index, which under a selective filter
can return fewer rows than asked); the scan covers only one person's rows.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import functools
import logging
import struct
import time
from collections.abc import Awaitable
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from sqlalchemy import (
    Text,
    and_,
    cast,
    func,
    literal,
    or_,
    select,
    text,
    true,
)
from sqlalchemy.dialects.postgresql import ARRAY
from sqlalchemy.ext.asyncio import AsyncSession

from src import models
from src.config import settings
from src.crud import vector_pack as vp
from src.crud.lifecycle import live_document_row, live_message_row
from src.db import api_max_overflow, api_pool_size
from src.exceptions import SearchTimeoutError, ValidationException
from src.utils import keyword as kw
from src.utils import temporal, trgm
from src.utils.said_time import (  # noqa: F401 (re-exported)
    ISO_TIMESTAMP_RE,
    UNKNOWN_LABEL,
    fact_said_at,
    label_day,
)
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
# Query-free overview: facts read per list (most derived, most recent) and newest messages.
OVERVIEW_FACTS = 50
OVERVIEW_MESSAGES = 10


class QueryVector:
    """The query embedding, given as a value or as something to await (the call still in
    flight). Statements that do not need it run first; ``get`` waits for it only when the
    vector ranking needs it."""

    def __init__(self, source: list[float] | Awaitable[list[float] | None] | None) -> None:
        self._source = source
        self._done = source is None or isinstance(source, list)
        self._value: list[float] | None = source if isinstance(source, list) else None

    async def get(self) -> list[float] | None:
        if not self._done:
            assert self._source is not None and not isinstance(self._source, list)
            self._value = await self._source
            self._done = True
        return self._value


@dataclass
class Item:
    kind: str  # "fact" | "message"
    id: str
    text: str
    said_at: dt.datetime | None  # None: no real time (said_time), rendered "date unknown"
    score: float = 0.0
    valid_to: dt.datetime | None = None
    superseded_by: str | None = None
    cited_by: frozenset[str] = frozenset()  # messages: facts that cite this message
    valid_from: dt.datetime | None = None
    # TEMPORAL_RECALL_SOURCE: facts: the member message the fact cites, a short verbatim span of it,
    # and whether this line shows the span (select_items).
    source_id: str | None = None
    source_span: str | None = None
    show_span: bool = False
    # sam-agreements (TEMPORAL_RECALL_AGREEMENTS): an agreement between the coach and the peer,
    # shown in its own section while current.
    agreement: bool = False
    # TEMPORAL_RECALL_DREAM_NOTES: a dream's conclusion, shown in its own section as the coach's
    # inference, never among the facts the member said.
    inferred: bool = False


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
    """The query's lexemes, and each 4+ letter word's own lexeme ('' for a stopword).
    One statement: both are pure functions of the query text."""
    q_tsv, pairs = (
        await db.execute(
            text(
                "SELECT to_tsvector('english', CAST(:query AS text))::text, "
                "(SELECT array_agg(ARRAY[w, strip(to_tsvector('english', w))::text] ORDER BY n) "
                "FROM unnest(CAST(:words AS text[])) WITH ORDINALITY AS u(w, n))"
            ),
            {"query": query, "words": words},
        )
    ).one()
    lexemes = list(kw.parse_tsvector(q_tsv))
    word_lex: dict[str, str] = {}
    for w, tsv in pairs or []:
        lx = list(kw.parse_tsvector(tsv))
        word_lex[w] = lx[0] if lx else ""
    return lexemes, word_lex


def stored_tsv(model: Any) -> Any:
    """SQL: the row's ``to_tsvector('english', content)``, read from content_tsv where it is
    stored (the trigger fills it on every write; scripts/backfill_content_tsv.py fills older
    rows) and computed only for a row still waiting for the backfill. Same value either way."""
    return func.coalesce(model.content_tsv, func.to_tsvector("english", model.content))


async def _keyword_ranks(
    db: AsyncSession,
    id_col: Any,
    content_col: Any,
    tsv_col: Any,
    where: list[Any],
    lexemes: list[str],
    word_lex: dict[str, str],
    stats_key: tuple[Any, ...] | None = None,
) -> tuple[dict[str, float], list[str]]:
    """(BM25 scores, fuzzy order) of ids for one corpus. ``tsv_col`` is the corpus's
    ``to_tsvector('english', content)`` as stored (stored_tsv), read instead of parsing every
    row on every recall. ``stats_key`` names the corpus for the cached BM25 statistics; None
    computes them on every call."""
    scores: dict[str, float] = {}
    doc_freq: dict[str, int] = {}
    if lexemes:
        tsq = func.to_tsquery("simple", _tsquery_or(lexemes))
        rows = (
            await db.execute(
                select(id_col, cast(tsv_col, Text))
                .where(*where, tsv_col.op("@@")(tsq))
                .order_by(func.ts_rank(tsv_col, tsq).desc(), id_col.collate("C"))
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
                db, stats_key, tsv_col, where, at_least=max(len(docs), *doc_freq.values(), 0)
            )
            scores = kw.bm25_scores(
                lexemes, docs, corpus_size=n, avg_doc_len=avgdl, doc_freq=doc_freq
            )
    return scores, await _fuzzy_order(
        db, id_col, content_col, where, kw.fuzzy_candidates(word_lex, doc_freq)
    )


async def _fuzzy_order(
    db: AsyncSession, id_col: Any, content_col: Any, where: list[Any], words: list[str]
) -> list[str]:
    """Ids by their best trigram word_similarity to any of ``words``: each word's top
    FUZZY_TOP at FUZZY_MIN_SIMILARITY or more. One statement for all the words (a lateral
    read per word), in word order and best first within a word, as the per-word loop it
    replaces read them."""
    if not words:
        return []
    w = func.unnest(cast(literal(words), ARRAY(Text))).table_valued("w", with_ordinality="n").render_derived(name="u")
    sim = func.word_similarity(w.c.w, content_col)
    per_word = (
        select(id_col.label("rid"), sim.label("sim"))
        .where(*where, w.c.w.op("<%")(content_col), sim >= FUZZY_MIN_SIMILARITY)
        .order_by(sim.desc(), id_col.collate("C"))
        .limit(FUZZY_TOP)
        .lateral("hit")
    )
    rows = (
        await db.execute(
            select(per_word.c.rid, per_word.c.sim)
            .select_from(w.join(per_word, true()))
            .order_by(w.c.n, per_word.c.sim.desc(), per_word.c.rid.collate("C"))
        )
    ).all()
    fuzzy_best: dict[str, float] = {}
    for rid, s_ in rows:
        key = str(rid)
        fuzzy_best[key] = max(fuzzy_best.get(key, 0.0), float(s_))
    return kw.ranked(fuzzy_best)


async def _corpus_stats_for(
    db: AsyncSession,
    key: tuple[Any, ...] | None,
    tsv: Any,
    where: list[Any],
    *,
    at_least: int = 0,
    computed: tuple[int, float | None] | None = None,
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
    if computed is not None:  # the same count and mean, from a member pack (_keyword_in_memory)
        n, avgdl = computed
    else:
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


def _fact_base_where(workspace_name: str, observer: str, observed: str, ref: dt.datetime) -> list[Any]:
    D = models.Document
    return [
        D.tenant_id == models.scoped_tenant_id(),
        D.workspace_name == workspace_name,
        live_document_row(workspace_name, peer_pair=(observer, observed)),
        or_(D.recorded_at.is_(None), D.recorded_at <= ref),
    ]


def _fact_level_where() -> list[Any]:
    """The level rules of recall; a row is a candidate when every condition holds."""
    D = models.Document
    where: list[Any] = []
    levels = sorted(settings.TEMPORAL.RECALL_LEVELS)
    if levels:  # The fact levels recall may show (empty: every level)
        where.append(D.level.in_(levels))
    if (not levels or "inductive" in levels) and settings.DREAM.INDUCTION_LEVEL == "L2":
        # Of the inductive rows only the counts of occasions written at L2 show; older trait-style
        # rows stay internal.
        where.append(or_(D.level != "inductive", D.internal_metadata["pattern_type"].astext == "occasions"))
    return where


def _fact_where(workspace_name: str, observer: str, observed: str, ref: dt.datetime) -> list[Any]:
    """The peer pair's live facts recorded by ``ref``: the candidates of every fact ranker."""
    return [*_fact_base_where(workspace_name, observer, observed, ref), *_fact_level_where()]


async def _excluded_fact_ids(
    db: AsyncSession, workspace_name: str, observer: str, observed: str, ref: dt.datetime
) -> set[str]:
    """The pair's live facts that the level rules keep out of recall (the member pack holds
    them all): usually the few rows a dream wrote."""
    D = models.Document
    rules = _fact_level_where()
    if not rules:
        return set()
    rows = await db.execute(
        select(D.id).where(*_fact_base_where(workspace_name, observer, observed, ref), ~and_(*rules))
    )
    return {str(r[0]) for r in rows.all()}


async def _fact_candidates(
    db: AsyncSession,
    workspace_name: str,
    observer: str,
    observed: str,
    query: str,
    qv: QueryVector | list[float] | None,
    ref: dt.datetime,
    lexemes: list[str],
    word_lex: dict[str, str],
) -> dict[str, float]:
    """The fused scores of the member's facts (see _fact_side)."""
    return (await _fact_side(db, workspace_name, observer, observed, qv, ref, lexemes, word_lex))[0]


async def _fact_side(
    db: AsyncSession,
    workspace_name: str,
    observer: str,
    observed: str,
    qv: QueryVector | list[float] | None,
    ref: dt.datetime,
    lexemes: list[str],
    word_lex: dict[str, str],
) -> tuple[dict[str, float], dict[str, vp.Row] | None]:
    """(fused scores, the member's fact rows by id when they came from the member pack)."""
    qv = qv if isinstance(qv, QueryVector) else QueryVector(qv)
    stats_key = ("facts", models.scoped_tenant_id(), workspace_name, observer, observed,
                 *sorted(settings.TEMPORAL.RECALL_LEVELS))
    if settings.TEMPORAL.VECTOR_PACK:
        view = await _pack_view(db, vp.FACT, workspace_name, observer, observed)
        if view is not None:
            ref_us = vp.us(ref)
            assert ref_us is not None
            # The pack holds every live fact: the level rules take out the rows they exclude.
            excluded = await _excluded_fact_ids(db, workspace_name, observer, observed, ref)
            eligible = [
                r for r in view.rows()
                if (r.recorded is None or r.recorded <= ref_us) and r.id not in excluded
            ]
            kw_ranks = await _keyword_in_memory(eligible, lexemes, word_lex, stats_key)
            # said DESC NULLS LAST, then id, as the SQL path orders them
            recent = [
                r.id for r in sorted(eligible, key=lambda r: (r.said is None, -(r.said or 0), r.id))[:RECENT_FACTS]
            ]
            vector: list[str] = []
            embedding = await qv.get()
            if embedding is not None:
                ids = {r.id for r in eligible}
                vector = [rid for rid, _ in await vp.vector_list(db, view, ids, embedding, VECTOR_TOP)]
            vp.counts["fact_pack"] += 1
            return fuse(vector, kw_ranks[0], kw_ranks[1], recent), view.by_id()
    vp.counts["source"] += 1
    D = models.Document
    said = fact_said_at(D)
    where = _fact_where(workspace_name, observer, observed, ref)
    bm25, fuzzy_order = await _keyword_ranks(
        db, D.id, D.content, stored_tsv(D), where, lexemes, word_lex, stats_key=stats_key,
    )
    rows = await db.execute(select(D.id).where(*where).order_by(said.desc().nulls_last(), D.id.collate("C")).limit(RECENT_FACTS))
    recent = [str(r[0]) for r in rows.all()]
    # The vector list last: it is the one statement that needs the query embedding, which
    # may still be in flight while the statements above run.
    vector = []
    embedding = await qv.get()
    if embedding is not None:
        dist = D.embedding.cosine_distance(embedding)
        rows = await db.execute(
            select(D.id).where(*where, D.embedding.isnot(None)).order_by(dist + 0, D.id.collate("C")).limit(VECTOR_TOP)
        )
        vector = [str(r[0]) for r in rows.all()]
    return fuse(vector, bm25, fuzzy_order, recent), None


def _message_where(workspace_name: str, observed: str, before: dt.datetime) -> list[Any]:
    M = models.Message
    return [
        M.tenant_id == models.scoped_tenant_id(),
        M.workspace_name == workspace_name,
        M.peer_name == observed,
        live_message_row(),
        M.created_at < before,
    ]


async def _pack_view(db: Any, kind: str, workspace_name: str, observer: str, observed: str) -> vp.View | None:
    """The member's pack with the rows changed since it was read laid over it, or None (read
    the source tables). Recall never builds or folds a pack: Cloud Run throttles the API's CPU
    outside a request, so the deriver builds them (vp.build_next) and folds after each pass."""
    pack = await vp.load(db, kind, workspace_name, observer, observed)
    if pack is None:
        vp.counts["no_pack"] += 1
        return None
    return await vp.view(db, pack, kind, workspace_name, observer, observed)


_D_WEIGHT = 0.1  # float4 0.1f, the default weight of to_tsvector's positions (D)


def _ts_rank_or(tf: dict[str, int], lexemes: list[str]) -> float:
    """Postgres ts_rank(tsvector, OR-tsquery) (tsrank.c calc_rank_or), with its float4
    arithmetic, for a vector whose positions all carry weight D, as to_tsvector writes them.
    Per matched lexeme with n positions: resj = sum(0.1f / j^2, j = 1..n) in float4, then
    res += ((0.1f + resj) - 0.1f) / 1.64493406685 (a double, stored back in float4); the sum
    divided by the number of distinct query lexemes. The SQL path orders and cuts its matches
    by this value (then id), so the in-memory path must reproduce it bit for bit."""
    # Postgres sums the distinct query lexemes in byte order (SortAndUniqItems), and float4
    # addition depends on the order.
    terms = sorted(set(lexemes), key=lambda t: t.encode())
    w = _f32(_D_WEIGHT)
    res = 0.0
    for t in terms:
        n = min(tf.get(t, 0), 256)  # a tsvector keeps at most 256 positions per lexeme
        if n:
            resj = 0.0
            for j in range(n):
                resj = _f32(resj + _f32(w / ((j + 1) * (j + 1))))
            res = _f32(res + _f32(_f32(w + resj) - w) / 1.64493406685)
    return _f32(res / len(terms)) if terms else 0.0


async def _keyword_in_memory(
    rows: list[vp.Row], lexemes: list[str], word_lex: dict[str, str], stats_key: tuple[Any, ...]
) -> tuple[dict[str, float], list[str]]:
    """_keyword_ranks over a member pack's eligible ``rows``: the same matches (the stored
    tsvector holds a query lexeme), read in the same order (ts_rank, then id), the same corpus
    statistics and the same trigram ranking (src/utils/trgm.py, a port of pg_trgm)."""
    scores: dict[str, float] = {}
    doc_freq: dict[str, int] = {}
    if lexemes:
        matches = [r for r in rows if any(lx in r.tf for lx in lexemes)]
        # As the SQL path reads them: by ts_rank, then id, at most KEYWORD_CAP (the order also
        # breaks ties in kw.ranked). ts_rank depends only on the query lexemes' counts, so it
        # is computed once per distinct count tuple.
        rank_of: dict[tuple[int, ...], float] = {}

        def rank(r: vp.Row) -> float:
            key = tuple(r.tf.get(lx, 0) for lx in lexemes)
            if key not in rank_of:
                rank_of[key] = _ts_rank_or(r.tf, lexemes)
            return rank_of[key]

        matches.sort(key=lambda r: (-rank(r), r.id))
        matches = matches[:KEYWORD_CAP]
        docs = {r.id: r.tf for r in matches}
        for tf in docs.values():
            for lx in lexemes:
                if lx in tf:
                    doc_freq[lx] = doc_freq.get(lx, 0) + 1
        if docs:
            total = sum(len(r.tf) for r in rows)
            # avg(length(tsv)) is numeric in Postgres; the same value as a float.
            avg = float(Decimal(total) / Decimal(len(rows))) if rows else None
            n, avgdl = await _corpus_stats_for(
                cast_session(None), stats_key, None, [], at_least=max(len(docs), *doc_freq.values(), 0),
                computed=(len(rows), avg),
            )
            scores = kw.bm25_scores(lexemes, docs, corpus_size=n, avg_doc_len=avgdl, doc_freq=doc_freq)
    return scores, _fuzzy_in_memory(rows, kw.fuzzy_candidates(word_lex, doc_freq))


def _f32(x: float) -> float:
    return struct.unpack("f", struct.pack("f", x))[0]


def _fuzzy_in_memory(rows: list[vp.Row], words: list[str]) -> list[str]:
    """_fuzzy_order over a member pack's rows: per word, the rows with word_similarity at
    FUZZY_MIN_SIMILARITY or more (and ``<%``), best FUZZY_TOP by (similarity, id)."""
    if not words:
        return []
    fuzzy_best: dict[str, float] = {}
    for word in words:
        wt = trgm.trigrams(word)
        # A multi-byte trigram is kept as its hashed form, which no substring test can find:
        # count it as present, so the filter below never drops a row Postgres would keep.
        plain = [t for t in wt if not t.startswith("0x")]
        hashed = len(wt) - len(plain)
        hits: list[tuple[float, str]] = []
        for r in rows:
            if r._padded is None:
                r._padded = trgm.padded_words(r.content)
            # word_similarity <= (the word's trigrams found anywhere in the text) / (its
            # trigrams), as float4 (pg_trgm's arithmetic), so this skips no true match.
            found = hashed + sum(1 for t in plain if t in r._padded)
            if _f32(found / max(len(wt), 1)) < trgm.WORD_SIMILARITY_THRESHOLD:
                continue
            if r._prepared is None:
                r._prepared = trgm.prepare(r.content)
            if not trgm.word_similarity_op(word, r._prepared):
                continue
            sim = trgm.word_similarity(word, r._prepared)
            if sim >= FUZZY_MIN_SIMILARITY:
                hits.append((sim, r.id))
        hits.sort(key=lambda h: (-h[0], h[1]))
        for sim, rid in hits[:FUZZY_TOP]:
            fuzzy_best[rid] = max(fuzzy_best.get(rid, 0.0), sim)
    return kw.ranked(fuzzy_best)


async def _message_candidates(
    db: AsyncSession,
    workspace_name: str,
    observed: str,
    qv: QueryVector | list[float] | None,
    ref: dt.datetime,
    cutoff: dt.datetime | None,
    lexemes: list[str],
    word_lex: dict[str, str],
) -> dict[str, float]:
    """The fused scores of the member's messages (see _message_scores)."""
    return (await _message_scores(db, workspace_name, observed, qv, ref, cutoff, lexemes, word_lex))[0]


async def _message_scores(
    db: AsyncSession,
    workspace_name: str,
    observed: str,
    qv: QueryVector | list[float] | None,
    ref: dt.datetime,
    cutoff: dt.datetime | None,
    lexemes: list[str],
    word_lex: dict[str, str],
) -> tuple[dict[str, float], dict[str, vp.Row] | None]:
    """(fused scores, the member's message rows by id when they came from the member pack)."""
    qv = qv if isinstance(qv, QueryVector) else QueryVector(qv)
    M = models.Message
    before = cutoff if cutoff is not None else ref + dt.timedelta(microseconds=1)
    where = _message_where(workspace_name, observed, before)
    stats_key = ("messages", models.scoped_tenant_id(), workspace_name, observed)
    if settings.TEMPORAL.VECTOR_PACK:
        view = await _pack_view(db, vp.MESSAGE, workspace_name, "", observed)
        if view is not None:
            before_us = vp.us(before)
            assert before_us is not None
            eligible = [r for r in view.rows() if r.created < before_us]
            kw_ranks = await _keyword_in_memory(eligible, lexemes, word_lex, stats_key)
            vector: list[str] = []
            embedding = await qv.get()
            if embedding is not None:
                ids = {r.id for r in eligible}
                top = await vp.vector_list(db, view, ids, embedding, VECTOR_TOP * 2)
                vector = list(dict.fromkeys(rid for rid, _ in top))[:VECTOR_TOP]
            vp.counts["message_pack"] += 1
            return fuse(vector, kw_ranks[0], kw_ranks[1]), view.by_id()
    bm25, fuzzy_order = await _keyword_ranks(
        db, M.public_id, M.content, stored_tsv(M), where, lexemes, word_lex, stats_key=stats_key,
    )
    # The vector list last (see _fact_side).
    vector = []
    embedding = await qv.get()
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
            .order_by(dist + 0, E.message_id.collate("C"))
            .limit(VECTOR_TOP * 2)
        )
        vector = list(dict.fromkeys(str(r[0]) for r in rows.all()))[:VECTOR_TOP]
    return fuse(vector, bm25, fuzzy_order), None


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
    qv: QueryVector | list[float] | None,
    ref: dt.datetime,
    skip: int,
    lexemes: list[str],
    word_lex: dict[str, str],
) -> tuple[dict[str, float], dict[str, vp.Row] | None]:
    """The recent-window cutoff and the message candidates on their own connection.
    ``budget_ms`` is the time the recall has left (None: the timeout is disabled)."""
    if budget_ms is not None and budget_ms <= 0:
        raise SearchTimeoutError()
    async with search_db("peers.context.hybrid.messages", budget_ms=budget_ms or 0) as raw_db:
        db = cast_session(BoundedSession(raw_db))
        cutoff = await _recent_cutoff(db, workspace_name, observed, ref, skip)
        return await _message_scores(db, workspace_name, observed, qv, ref, cutoff, lexemes, word_lex)


async def hybrid_peer_context(
    workspace_name: str,
    *,
    observer: str,
    observed: str,
    query: str,
    embedding: list[float] | Awaitable[list[float] | None] | None,
    reference_time: dt.datetime | None = None,
    max_tokens: int | None = None,
    skip_recent_messages: int | None = None,
    tuning: dict[str, Any] | None = None,
) -> str:
    """The rendered memories for ``query``: see the module docstring. ``embedding`` may be
    the embedding call still in flight (QueryVector)."""
    qv = QueryVector(embedding)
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
                    search_time_left_ms(raw_db), workspace_name, observed, qv, ref, skip, lexemes, word_lex
                )
            )
            # A done callback runs however the task ends, also when it is cancelled before it starts.
            message_side.add_done_callback(_free_second_connection)
        try:
            fact_scores, fact_rows = await _fact_side(
                db, workspace_name, observer, observed, qv, ref, lexemes, word_lex
            )
            if message_side is not None:
                msg_scores, msg_rows = await message_side
            else:
                cutoff = await _recent_cutoff(db, workspace_name, observed, ref, skip)
                msg_scores, msg_rows = await _message_scores(
                    db, workspace_name, observed, qv, ref, cutoff, lexemes, word_lex
                )
        except BaseException:
            if message_side is not None and not message_side.done():
                message_side.cancel()
                await asyncio.gather(message_side, return_exceptions=True)
            raise

        await _pin_agreements(db, workspace_name, observer, observed, ref, fact_scores)
        facts, messages = await _load_items(
            db, workspace_name, fact_scores, msg_scores, words, observed, fact_rows, msg_rows
        )

    return _select_and_render(facts, messages, budget, ref, observed, tt, past)


async def _pin_agreements(
    db: AsyncSession, workspace_name: str, observer: str, observed: str, ref: dt.datetime,
    fact_scores: dict[str, float],
) -> None:
    """sam-agreements: the TEMPORAL_RECALL_AGREEMENTS newest current agreements go to the top
    of ``fact_scores``, whatever the query: how to speak to the peer and what the coach promised
    hold in every reply. No-op when the setting is 0."""
    n = settings.TEMPORAL.RECALL_AGREEMENTS
    if not n:
        return
    D = models.Document
    rows = await db.execute(
        select(D.id).where(
            *_fact_where(workspace_name, observer, observed, ref),
            D.valid_to.is_(None),
            D.internal_metadata["fact_kind"].astext == "agreement",
        ).order_by(fact_said_at(D).desc().nulls_last(), D.id).limit(n)
    )
    ids = [str(r[0]) for r in rows.all()]
    top = max(fact_scores.values(), default=0.0) + 1.0
    for rank, rid in enumerate(ids):
        fact_scores[rid] = top + (len(ids) - rank)  # newest first


async def _overview_scores(
    db: AsyncSession, workspace_name: str, observer: str, observed: str, ref: dt.datetime
) -> tuple[dict[str, float], dict[str, float]]:
    """(fact scores, message scores) with no query. Facts: RRF of most derived (what the
    person keeps coming back to) and most recent (where things stand now), equal weight. The
    derived list holds only facts derived more than once: most facts are derived once, and
    with them the list would be a second recency list, giving recent facts double weight.
    Messages: the peer's newest at ``ref``, with no recent window left out, since a push is
    read outside the chat."""
    D, M = models.Document, models.Message
    where = _fact_where(workspace_name, observer, observed, ref)
    said = fact_said_at(D)
    derived = await db.execute(
        select(D.id)
        .where(*where, D.times_derived > 1)
        .order_by(D.times_derived.desc(), said.desc().nulls_last(), D.id.collate("C"))
        .limit(OVERVIEW_FACTS)
    )
    recent = await db.execute(
        select(D.id).where(*where).order_by(said.desc().nulls_last(), D.id.collate("C")).limit(OVERVIEW_FACTS)
    )
    fact_scores = kw.rrf([[str(r[0]) for r in derived.all()], [str(r[0]) for r in recent.all()]])
    newest = await db.execute(
        select(M.public_id)
        .where(
            M.tenant_id == models.scoped_tenant_id(),
            M.workspace_name == workspace_name,
            M.peer_name == observed,
            live_message_row(),
            M.created_at <= ref,
        )
        .order_by(M.created_at.desc(), M.id.desc())
        .limit(OVERVIEW_MESSAGES)
    )
    return fact_scores, kw.rrf([[str(r[0]) for r in newest.all()]])


async def overview_peer_context(
    workspace_name: str,
    *,
    observer: str,
    observed: str,
    reference_time: dt.datetime | None = None,
    max_tokens: int | None = None,
    tuning: dict[str, Any] | None = None,
) -> str:
    """What is known about ``observed`` with no query, rendered as ``hybrid_peer_context``
    renders a recall: see the module docstring. A closed fact counts at SUPERSEDED_WEIGHT
    and, when kept, sits under "Earlier facts, no longer current" with the fact that
    replaced it, so the reader never takes it for the current state."""
    tt = TimeTuning.parse(tuning)
    budget = max_tokens or settings.TEMPORAL.DEFAULT_MAX_TOKENS
    async with search_db("peers.context.overview", budget_ms=settings.TEMPORAL.CONTEXT_TIMEOUT_MS) as raw_db:
        db = cast_session(BoundedSession(raw_db))
        ref = _aware(reference_time) or await _reference_time(db, workspace_name, observed)
        fact_scores, msg_scores = await _overview_scores(db, workspace_name, observer, observed, ref)
        await _pin_agreements(db, workspace_name, observer, observed, ref, fact_scores)
        facts, messages = await _load_items(db, workspace_name, fact_scores, msg_scores, [], observed)
    return _select_and_render(facts, messages, budget, ref, observed, tt, past=False)


async def _load_items(
    db: AsyncSession,
    workspace_name: str,
    fact_scores: dict[str, float],
    msg_scores: dict[str, float],
    words: list[str],
    observed: str = "",
    fact_rows: dict[str, vp.Row] | None = None,
    msg_rows: dict[str, vp.Row] | None = None,
) -> tuple[dict[str, Item], dict[str, Item]]:
    """The ranked facts and messages as Items: a kept superseded fact brings its successor,
    a message knows which facts cite it, and messages carry MESSAGE_WEIGHT. ``fact_rows`` /
    ``msg_rows``: the member pack's rows, when the scores came from it (the same fields, in
    the same id order, with no read)."""
    D = models.Document
    pinned = settings.TEMPORAL.RECALL_AGREEMENTS > 0  # sam-agreements: own section
    notes = settings.TEMPORAL.RECALL_DREAM_NOTES  # Own section
    fact_ids = kw.ranked(fact_scores)[:150]
    facts: dict[str, Item] = {}
    missing: list[str] = []
    levels = sorted(settings.TEMPORAL.RECALL_LEVELS)
    rules = bool(levels) or pinned or notes

    async def read_sql(ids: list[str], score: float | None, *, successors: bool) -> None:
        sel = select(D.id, D.content, fact_said_at(D), D.valid_to, D.superseded_by, D.valid_from,
                     D.internal_metadata["fact_kind"].astext, D.level).where(
            D.tenant_id == models.scoped_tenant_id(), D.workspace_name == workspace_name, D.id.in_(ids),
            *([D.deleted_at.is_(None), *([D.level.in_(levels)] if levels else [])] if successors else []),
        ).order_by(D.id.collate("C"))  # id order: items with equal scores keep one order (select_items is stable)
        for rid, content, said_at, valid_to, sup, valid_from, kind, level in (await db.execute(sel)).all():
            facts[rid] = Item("fact", rid, content, _aware(said_at), fact_scores[rid] if score is None else score,
                              _aware(valid_to), sup, valid_from=_aware(valid_from),
                              agreement=pinned and kind == "agreement", inferred=notes and level != "explicit")

    if fact_ids and fact_rows is not None:
        pack_ids = [i for i in fact_ids if i in fact_rows]
        for rid in sorted(pack_ids):
            facts[rid] = _fact_item(fact_rows[rid], fact_scores[rid])
        # A pinned agreement can lie outside the pack (it came from the source tables).
        if len(pack_ids) < len(fact_ids):
            await read_sql([i for i in fact_ids if i not in fact_rows], None, successors=False)
        succ = sorted({f.superseded_by for f in facts.values() if f.superseded_by and f.superseded_by not in facts})
        for rid in [m for m in succ if m in fact_rows]:
            facts[rid] = _fact_item(fact_rows[rid], 0.0)
        # The pack rows carry no level or kind: the rules read them for the facts shown.
        if rules and pack_ids:
            for rid, kind, level in (await db.execute(
                select(D.id, D.internal_metadata["fact_kind"].astext, D.level).where(
                    D.tenant_id == models.scoped_tenant_id(), D.workspace_name == workspace_name,
                    D.id.in_([i for i in facts if i in fact_rows]),
                )
            )).all():
                if rid not in fact_ids and levels and level not in levels:
                    del facts[rid]  # a successor of a level recall does not show
                else:
                    facts[rid].agreement = pinned and kind == "agreement"
                    facts[rid].inferred = notes and level != "explicit"
        # A successor outside this member's live facts is read as the SQL path reads it.
        missing = [m for m in succ if m not in fact_rows]
    elif fact_ids:
        await read_sql(fact_ids, None, successors=False)
        # A superseded fact is shown with its successor, so the reader sees what replaced it. A
        # successor of a level recall does not show (a dream conclusion when TEMPORAL_RECALL_LEVELS
        # is ["explicit"]) is not brought in.
        missing = [f.superseded_by for f in facts.values() if f.superseded_by and f.superseded_by not in facts]
    if missing:
        await read_sql(missing, 0.0, successors=True)

    M = models.Message
    msg_ids = kw.ranked(msg_scores)[:100]
    messages: dict[str, Item] = {}
    if msg_ids and msg_rows is not None:
        for pid in sorted(msg_ids):
            r = msg_rows[pid]
            messages[pid] = Item("message", pid, kw.snippet(r.content, words, MESSAGE_SNIPPET_CHARS),
                                 vp.at(r.created), msg_scores[pid] * MESSAGE_WEIGHT,
                                 cited_by=frozenset(r.cited_by))
    elif msg_ids:
        # The rows and the facts that cite each one, in one statement.
        C = models.ConclusionSourceMessage
        cited_by = (
            select(func.array_agg(C.conclusion_id))
            .where(C.tenant_id == models.scoped_tenant_id(), C.message_id == M.public_id)
            .correlate(M)
            .scalar_subquery()
        )
        rows = await db.execute(
            select(M.public_id, M.content, M.created_at, cited_by).where(
                M.tenant_id == models.scoped_tenant_id(), M.workspace_name == workspace_name, M.public_id.in_(msg_ids)
            ).order_by(M.public_id.collate("C"))
        )
        for pid, content, created_at, cites in rows.all():
            messages[pid] = Item("message", pid, kw.snippet(content, words, MESSAGE_SNIPPET_CHARS),
                                 _aware(created_at), msg_scores[pid] * MESSAGE_WEIGHT,
                                 cited_by=frozenset(cites or ()))
    if settings.TEMPORAL.RECALL_SOURCE and facts and observed:
        await _attach_sources(db, workspace_name, observed, facts)
    return facts, messages


async def _attach_sources(db: AsyncSession, workspace_name: str, observed: str, facts: dict[str, Item]) -> None:
    """Give each fact the first message of the member it cites and a span of that message:
    at most TEMPORAL_RECALL_SOURCE_CHARS characters, around the fact's own words."""
    C, M = models.ConclusionSourceMessage, models.Message
    rows = await db.execute(
        select(C.conclusion_id, M.public_id, M.content)
        .join(M, (M.tenant_id == C.tenant_id) & (M.workspace_name == C.workspace_name)
              & (M.public_id == C.message_id))
        .where(C.tenant_id == models.scoped_tenant_id(), C.workspace_name == workspace_name,
               C.conclusion_id.in_(list(facts)), M.peer_name == observed)
        .order_by(C.conclusion_id, C.position)
    )
    width = settings.TEMPORAL.RECALL_SOURCE_CHARS
    for fid, mid, content in rows.all():
        f = facts[fid]
        if f.source_id is None:
            f.source_id = mid
            f.source_span = source_span(content, f.text, width)


def source_span(message: str, fact: str, width: int) -> str:
    """The part of ``message`` the fact rests on, verbatim: the whole message when it fits,
    else a window around the first of the fact's words it holds. Double quotes become single
    ones, so the span can sit inside the line's quotes."""
    return kw.snippet(message, kw.query_words(fact), width).replace('"', "'")


def _select_and_render(
    facts: dict[str, Item], messages: dict[str, Item], budget: int, ref: dt.datetime,
    peer: str, tt: TimeTuning, past: bool,
) -> str:
    """Closed facts at SUPERSEDED_WEIGHT unless the query asks about the past; then the items
    that fit ``budget``, rendered in sections."""
    for f in facts.values():
        if f.valid_to is not None and not past:
            f.score *= SUPERSEDED_WEIGHT
    chosen = select_items(list(facts.values()), list(messages.values()), budget, ref, peer, tt,
                          sources=settings.TEMPORAL.RECALL_SOURCE)
    return render_within(chosen, ref, peer, tt, budget)


def _fact_item(r: vp.Row, score: float) -> Item:
    return Item("fact", r.id, r.content, vp.from_us(r.said), score,
                vp.from_us(r.valid_to), r.superseded_by, valid_from=vp.from_us(r.valid_from))


_time_span = functools.lru_cache(maxsize=16384)(temporal.time_span)


def _span(item: Item, ref: dt.datetime) -> temporal.Span | None:
    """The span a fact is about (``temporal.time_span``), from its text and the day it was
    said in the user's zone. The stored ``valid_from`` is the write-time resolver's one day in
    UTC terms: it stays for supersede and is not used here."""
    if item.kind != "fact" or item.said_at is None:
        return None
    return _time_span(item.text, local_day(item.said_at, ref))


def _today(ref: dt.datetime) -> dt.date:
    """The last day sure to have passed for the user at ``ref``: today in their zone when the
    caller sent it, else the UTC day before, since their day may still be the UTC day before."""
    return ref.date() if zone_known(ref) else ref.date() - dt.timedelta(days=1)


def _is_plan(span: temporal.Span | None, item: Item, ref: dt.datetime) -> bool:
    return (span is not None and span.precision != "since" and item.said_at is not None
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
    if span is None or item.said_at is None:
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
    """One rendered line. Every date in it comes from ``item.said_at`` (said_time's rule) or the
    fact's ``valid_to``; a fact with no real said time shows "date unknown", never a guess."""
    d = label_day(item.said_at, ref)
    when_said = UNKNOWN_LABEL if item.said_at is None else f"{d}, {age(item.said_at, ref)}"
    if item.kind == "message":
        return f'- [{when_said}] "{item.text}"'
    said = f' (their words: "{item.source_span}")' if item.show_span and item.source_span else ""
    if item.valid_to is not None:
        return f"- [{d} to {local_day(item.valid_to, ref).isoformat()}] {item.text}{said}"
    when = _note(item, ref, tt) if (tt.plan_clock or tt.event_days) else ""
    return f"- [{when_said}] {item.text}{when}{said}"


SECTIONS = (
    ("agreements", "Agreed between {peer} and the coach, still in place (date agreed):"),
    ("current", "Current facts (date said):"),
    ("passed", "Plans whose date has passed, outcome unknown (date said):"),
    ("notes", "Coach's notes, inferred from what {peer} said, not said by {peer} (date noted):"),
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
    if item.agreement:
        return "agreements"
    if item.inferred:
        return "notes"
    if tt.plan_clock and ref is not None and _is_passed_plan(item, ref):
        return "passed"
    return "current"


def select_items(
    facts: list[Item], messages: list[Item], budget: int, ref: dt.datetime, peer: str = "",
    tt: TimeTuning = NO_TUNING, *, sources: bool = False,
) -> list[Item]:
    """Items in fused-score order while they fit ``budget`` tokens (section headings
    counted, chars / 4 over the whole text). A kept superseded fact brings its successor
    along when that fits. Items are costed as OFF renders them (bare text, no time notes), so
    the time notes never change which items are kept (render_within then holds the text to
    the budget). ``tt`` is accepted for callers and not used.

    ``sources`` off: a message that a kept fact cites is skipped. On: it is not, and a fact shows
    the span of the message it cites unless that message is already on the list, as a message or as
    an earlier fact's span; the span is in the fact's cost."""
    del tt
    by_id = {f.id: f for f in facts}
    pool = sorted([*facts, *messages], key=lambda i: -i.score)
    chosen: list[Item] = []
    chosen_ids: set[str] = set()
    sections: set[str] = set()
    used = 0  # characters, newlines included

    spans: set[str] = set()  # source messages already shown, as a message or a span

    def cost(it: Item) -> int:
        """Characters this item adds to the rendered text, its heading included."""
        it.show_span = bool(sources and it.source_span and it.source_id not in chosen_ids
                            and it.source_id not in spans)
        sec = _section(it, ref, OFF)
        head = 0 if sec in sections else len(_heading(sec, OFF).format(peer=peer)) + 1
        return head + len(_line(it, ref, OFF)) + 1

    def take(it: Item) -> bool:
        nonlocal used
        if it.id in chosen_ids:
            return False
        if not sources and it.cited_by & chosen_ids:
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
        if it.show_span and it.source_id:
            spans.add(it.source_id)
        return True

    for it in pool:
        if it.score <= 0:
            continue
        if take(it) and it.superseded_by and it.superseded_by in by_id:
            take(by_id[it.superseded_by])
    for it in chosen:
        # A message taken after the fact that showed its span: the message says it in full.
        if it.show_span and it.source_id in chosen_ids:
            it.show_span = False
    return chosen


def render(items: list[Item], ref: dt.datetime, peer: str, tt: TimeTuning = NO_TUNING,
           bare: frozenset[str] = frozenset()) -> str:
    """Items in sections. An item in ``bare`` renders as OFF does: no time note, and in the
    section OFF puts it in."""
    def mode(i: Item) -> TimeTuning:
        return OFF if i.id in bare else tt

    out: list[str] = []
    for key, _ in SECTIONS:
        group = sorted((i for i in items if _section(i, ref, mode(i)) == key), key=lambda i: (i.said_at is not None, i.said_at or ref))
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
