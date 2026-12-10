"""Re-judge sweep: walk a collection's current facts and judge each one alone against the facts said
before it, so a store built in the bulk shape (one supersede call for up to PENDING_LIMIT new facts)
gets the closes a one-fact call would have made.


How:
1. Facts: the collection's current live explicit facts (valid_to NULL, already through the
   temporal step), oldest said first. Facts with no subject key get one from the tagger first
   (subject_keys.fill_subjects; in a dry run the keys are kept in memory only).
2. For each fact, in said order: candidates are the current facts said before it of the same
   kind (agreement or fact): up to ``subject_candidates`` with its subject key, nearest first,
   then the VECTOR_CANDIDATES nearest within VECTOR_MAX_DISTANCE (temporal_facts' numbers). A
   fact with no candidate is not judged.
3. One judge call per fact: temporal_facts' prompt with one NEW fact, its cited words and its
   own candidates. Facts are taken ``concurrency`` at a time in said order (a window); each
   window sees the closes of the windows before it.
4. Each close follows the step's time rule: the OLD fact is closed by the NEW one, unless the
   NEW fact is about a time before the OLD one began (history), when the NEW one is closed. A
   "corrected" label on a history pair closes nothing here (the step's correction guard needs
   more than the sweep reads). A row is closed once, by the first closer in said order.
5. ``dry_run``: nothing is written, closes are only counted. Otherwise each window's closes are
   written under the collection's temporal lease (the same compare-and-set rows as the step),
   each only if the row is still current, and the card is marked stale after.

Limits: ``max_calls`` (judge calls) and ``calls_per_minute`` (a pause between call starts).
"""

from __future__ import annotations

import asyncio
import datetime as dt
import logging
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from sqlalchemy import func, select, update

from src import models
from src.config import ConfiguredModelSettings, settings
from src.crud import temporal_facts as tf
from src.crud.lifecycle import live_document_row
from src.dependencies import tracked_db
from src.llm import honcho_llm_call

logger = logging.getLogger(__name__)

DEFAULT_SUBJECT_CANDIDATES = 8


@dataclass
class SweepFact:
    id: str
    content: str
    said_at: dt.datetime
    valid_from: dt.datetime
    subject: str | None = None
    agreement: bool = False
    source: str | None = None


@dataclass
class SweepClose:
    closed: str
    closer: str
    history: bool  # the NEW fact was closed (it is about an earlier time)
    reason: str = "changed"
    via_subject: bool = False  # the OLD fact was a candidate only through the subject key


@dataclass
class RejudgeResult:
    facts: int = 0
    judged: int = 0
    calls: int = 0
    failed_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    candidates: int = 0
    subject_only_candidates: int = 0
    corrected_history_skipped: int = 0
    closes: list[SweepClose] = field(default_factory=list)
    written: int = 0
    stopped_at_max_calls: bool = False
    tag_calls: int = 0
    tag_input_tokens: int = 0
    tag_output_tokens: int = 0
    ms: float = 0.0


def sweep_candidates(i: int, facts: list[SweepFact], vecs: np.ndarray, open_: list[bool], *,
                     subject_candidates: int, vector_candidates: int = tf.VECTOR_CANDIDATES,
                     max_distance: float = tf.VECTOR_MAX_DISTANCE) -> tuple[list[int], int]:
    """Candidate indices for facts[i] (facts in said order, ``vecs`` their unit vectors): open
    facts before it of the same kind, the same-subject ones first (nearest first, at most
    ``subject_candidates``), then the ``vector_candidates`` nearest within ``max_distance``.
    Also returns how many came only through the subject key."""
    if i == 0:
        return [], 0
    me = facts[i]
    d = 1.0 - vecs[:i] @ vecs[i]
    ok = np.array([open_[j] and facts[j].agreement == me.agreement for j in range(i)], dtype=bool)
    order = [int(j) for j in np.argsort(d, kind="stable") if ok[j]]
    near = [j for j in order if d[j] <= max_distance][:vector_candidates]
    first: list[int] = []
    if subject_candidates and me.subject:
        first = [j for j in order if facts[j].subject == me.subject][:subject_candidates]
    picked = list(dict.fromkeys([*first, *near]))
    return picked, sum(1 for j in first if j not in near)


def _decide(new: SweepFact, old: SweepFact) -> bool:
    """True when the pair closes the NEW fact (history): it is about a time before the OLD one
    began and before the OLD one was said (temporal_facts._closes_new; OLD is said first here)."""
    p = tf.Pending(new.id, new.content, new.said_at, new.valid_from, None)
    o = tf.Old(old.id, old.content, old.said_at, old.valid_from)
    return tf._closes_new(p, o)  # pyright: ignore[reportPrivateUsage]


JudgeCall = Callable[[str, int], Awaitable[Any]]  # (prompt, max_tokens) -> response with .content


async def rejudge_facts(
    peer: str, facts: list[SweepFact], vecs: np.ndarray, *,
    subject_candidates: int = DEFAULT_SUBJECT_CANDIDATES, concurrency: int = 8,
    max_calls: int | None = None, calls_per_minute: float = 120.0,
    judge: JudgeCall | None = None,
    load_sources: Callable[[list[SweepFact], dict[str, list[str]]], Awaitable[None]] | None = None,
    on_window: Callable[[list[SweepClose]], Awaitable[int]] | None = None,
    keep_events: bool | None = None, state_rules: bool | None = None,
    result: RejudgeResult | None = None,
) -> RejudgeResult:
    """The sweep over ``facts`` (said order) with their unit vectors; no database use. ``judge``
    makes the call (default: the deriver's model through honcho_llm_call); ``load_sources``
    fills each window's ``source``; ``on_window`` writes a window's closes (returns rows written)."""
    res = result or RejudgeResult()
    res.facts = len(facts)
    keep_events = settings.TEMPORAL.KEEP_EVENTS if keep_events is None else keep_events
    state_rules = settings.TEMPORAL.SUPERSEDE_STATE_RULES if state_rules is None else state_rules
    open_ = [True] * len(facts)
    gap = 60.0 / calls_per_minute if calls_per_minute > 0 else 0.0
    pace = asyncio.Lock()
    last = [0.0]

    async def call(prompt: str) -> Any:
        if gap:
            async with pace:
                wait = last[0] + gap - time.monotonic()
                if wait > 0:
                    await asyncio.sleep(wait)
                last[0] = time.monotonic()
        if judge is not None:
            return await judge(prompt, tf.SUPERSEDE_MAX_TOKENS)
        return await honcho_llm_call(
            model_config=settings.DERIVER.MODEL_CONFIG, prompt=prompt, max_tokens=tf.SUPERSEDE_MAX_TOKENS,
            response_model=tf.SupersedeOutput, json_mode=True, enable_retry=True, retry_attempts=3,
            trace_name="temporal_rejudge",
        )

    async def one(i: int, cands: list[int], subject_only: set[int]) -> list[SweepClose]:
        me = facts[i]
        p = tf.Pending(me.id, me.content, me.said_at, me.valid_from, None, source=me.source,
                       agreement=me.agreement)
        olds = sorted(cands, key=lambda j: (facts[j].said_at, facts[j].id))
        old_list = [tf.Old(facts[j].id, facts[j].content, facts[j].said_at, facts[j].valid_from,
                           agreement=facts[j].agreement) for j in olds]
        prompt = tf.supersede_prompt(peer, [p], old_list, keep_events, state_rules)
        try:
            r = await call(prompt)
        except Exception:  # noqa: BLE001 - this fact stays as it is
            logger.warning("rejudge: judge call failed for one fact", exc_info=True)
            res.failed_calls += 1
            return []
        res.calls += 1
        res.input_tokens += getattr(r, "input_tokens", 0) or 0
        res.output_tokens += getattr(r, "output_tokens", 0) or 0
        out: list[SweepClose] = []
        content = r.content
        if not isinstance(content, tf.SupersedeOutput):
            res.failed_calls += 1
            return []
        for choice in content.closes:
            if choice.new != 1:
                continue
            for o in choice.old:
                if not 1 <= o <= len(olds):
                    continue
                j = olds[o - 1]
                if facts[j].agreement != me.agreement or facts[j].id == me.id:
                    continue
                history = _decide(me, facts[j])
                if history and choice.reason == "corrected":
                    res.corrected_history_skipped += 1
                    continue
                closed, closer = (me.id, facts[j].id) if history else (facts[j].id, me.id)
                out.append(SweepClose(closed, closer, history, choice.reason, via_subject=j in subject_only))
        return out

    index = {f.id: k for k, f in enumerate(facts)}
    i = 0
    while i < len(facts):
        window: list[tuple[int, list[int], set[int]]] = []
        while i < len(facts) and len(window) < max(1, concurrency):
            cands, n_subj = sweep_candidates(i, facts, vecs, open_, subject_candidates=subject_candidates)
            if cands:
                near_only = set(sweep_candidates(i, facts, vecs, open_, subject_candidates=0)[0])
                window.append((i, cands, {j for j in cands if j not in near_only}))
                res.candidates += len(cands)
                res.subject_only_candidates += n_subj
            i += 1
        if not window:
            continue
        if max_calls is not None and res.calls + res.failed_calls + len(window) > max_calls:
            window = window[:max(0, max_calls - res.calls - res.failed_calls)]
            res.stopped_at_max_calls = True
            if not window:
                break
        if load_sources is not None:
            await load_sources([facts[k] for k, _, _ in window],
                               {facts[k].id: [facts[j].content for j in c] for k, c, _ in window})
        res.judged += len(window)
        got = await asyncio.gather(*(one(k, c, s) for k, c, s in window))
        fresh: list[SweepClose] = []
        for closes in got:  # window order is said order: the earliest closer wins
            for c in closes:
                k = index[c.closed]
                if not open_[k]:
                    continue
                open_[k] = False
                fresh.append(c)
        res.closes.extend(fresh)
        if on_window is not None and fresh:
            res.written += await on_window(fresh)
        if res.stopped_at_max_calls:
            break
    return res


# ---------------------------------------------------------------------------------------------
# The database side


async def load_collection_facts(workspace_name: str, observer: str, observed: str
                                ) -> tuple[list[SweepFact], np.ndarray]:
    """The collection's current live explicit facts through the temporal step, oldest said
    first, with unit vectors. Facts with no embedding are left out."""
    D = models.Document
    facts: list[SweepFact] = []
    rows: list[np.ndarray] = []
    async with tracked_db("temporal.rejudge.read", read_only=True) as db:
        for rid, content, rec, vf, meta, raw in (await db.execute(
            select(D.id, D.content, D.recorded_at, D.valid_from, D.internal_metadata, func.vector_send(D.embedding))
            .where(D.tenant_id == models.scoped_tenant_id(), D.workspace_name == workspace_name,
                   D.observer == observer, D.observed == observed, D.level == "explicit",
                   D.valid_to.is_(None), D.recorded_at.isnot(None), D.embedding.isnot(None),
                   live_document_row(workspace_name, peer_pair=(observer, observed)))
            .order_by(D.recorded_at, D.id)
        )).all():
            m = meta or {}
            v = np.frombuffer(raw, dtype=">f4", offset=4).astype(np.float32)
            n = float(np.linalg.norm(v))
            if not n:
                continue
            rows.append(v / n)
            facts.append(SweepFact(rid, content, tf._utc(rec), tf._utc(vf or rec),  # pyright: ignore[reportPrivateUsage]
                                   subject=m.get("subject") or None,
                                   agreement=m.get("fact_kind") == "agreement"))
    vecs = np.stack(rows) if rows else np.zeros((0, 1), dtype=np.float32)
    return facts, vecs


async def _load_sources_db(workspace_name: str, observed: str, window: list[SweepFact],
                           olds: dict[str, list[str]]) -> None:
    pend = [tf.Pending(f.id, f.content, f.said_at, f.valid_from, None, agreement=f.agreement) for f in window]
    async with tracked_db("temporal.rejudge.sources", read_only=True) as db:
        await tf._load_sources(db, models.scoped_tenant_id(), workspace_name, observed, pend, olds)  # pyright: ignore[reportPrivateUsage]
    for f, p in zip(window, pend, strict=True):
        f.source = p.source


async def _write_window(workspace_name: str, observer: str, observed: str, closes: list[SweepClose],
                        by_id: dict[str, SweepFact]) -> int:
    """Write one window's closes under the collection's lease, each only if the row is still
    current and its closer still live. Waits for a busy lease (a running step) up to ~2 min."""
    D = models.Document
    token = uuid.uuid4().hex
    for attempt in range(60):
        if await tf.take_lease(workspace_name, observer, observed, token):
            break
        await asyncio.sleep(2 if attempt < 59 else 0)
    else:
        logger.warning("rejudge: lease busy for %s/%s, %d closes not written", observer, observed, len(closes))
        return 0
    live = live_document_row(workspace_name, peer_pair=(observer, observed))
    n = 0
    try:
        async with tracked_db("temporal.rejudge.write") as db:
            ids = sorted({c.closed for c in closes} | {c.closer for c in closes})
            alive = set((await db.execute(
                select(D.id).where(D.tenant_id == models.scoped_tenant_id(), D.workspace_name == workspace_name,
                                   D.id.in_(ids), live).order_by(D.id).with_for_update()
            )).scalars().all())
            for c in closes:
                if c.closed not in alive or c.closer not in alive:
                    continue
                closed, closer = by_id[c.closed], by_id[c.closer]
                if c.history:
                    ended = max(closer.valid_from, closed.valid_from)
                else:
                    ended = min(closer.valid_from, closer.said_at)
                    if ended < closed.valid_from:
                        ended = max(closer.said_at, closed.valid_from)
                r = await db.execute(
                    update(D).where(D.tenant_id == models.scoped_tenant_id(), D.workspace_name == workspace_name,
                                    D.id == c.closed, D.valid_to.is_(None))
                    .values(valid_to=ended, superseded_by=c.closer))
                n += r.rowcount or 0
            await db.commit()
    finally:
        await tf.release_lease(workspace_name, observer, observed, token)
    return n


async def rejudge_collection(
    workspace_name: str, observer: str, observed: str, *, dry_run: bool = True,
    subject_candidates: int = DEFAULT_SUBJECT_CANDIDATES, tag: bool = True, concurrency: int = 8,
    max_calls: int | None = None, calls_per_minute: float = 120.0,
    tag_model: ConfiguredModelSettings | None = None,
) -> RejudgeResult:
    """The re-judge sweep over one collection (module docstring). ``dry_run`` (the default)
    writes nothing, the subject keys included, and only counts the closes it would make."""
    from src.crud import subject_keys as sk

    t0 = time.perf_counter()
    res = RejudgeResult()
    facts, vecs = await load_collection_facts(workspace_name, observer, observed)
    if tag and subject_candidates:
        missing = [(f.id, f.content) for f in facts if f.subject is None and not f.agreement]
        if missing:
            known = await sk.subject_vocabulary(workspace_name, observer, observed)

            async def store(got: dict[str, str]) -> None:
                await sk.write_subjects(workspace_name, got)

            tags = await sk.tag_subjects(observed, missing, known, model_config=tag_model,
                                         on_batch=None if dry_run else store)
            res.tag_calls, res.tag_input_tokens, res.tag_output_tokens = (
                tags.calls, tags.input_tokens, tags.output_tokens)
            for f in facts:
                if f.id in tags.subjects:
                    f.subject = tags.subjects[f.id] or None
    by_id = {f.id: f for f in facts}

    async def sources(window: list[SweepFact], olds: dict[str, list[str]]) -> None:
        await _load_sources_db(workspace_name, observed, window, olds)

    async def write(closes: list[SweepClose]) -> int:
        return await _write_window(workspace_name, observer, observed, closes, by_id)

    await rejudge_facts(observed, facts, vecs, subject_candidates=subject_candidates, concurrency=concurrency,
                        max_calls=max_calls, calls_per_minute=calls_per_minute, load_sources=sources,
                        on_window=None if dry_run else write, result=res)
    if res.written:
        from src.crud.card_staleness import mark_card_stale

        await mark_card_stale(workspace_name, observer, observed, [(c.closed, c.closer) for c in res.closes])
    res.ms = (time.perf_counter() - t0) * 1000
    logger.info("rejudge %s/%s: %d facts, %d judged, %d calls (%d failed), %d closes (%d written)%s",
                observer, observed, res.facts, res.judged, res.calls, res.failed_calls, len(res.closes),
                res.written, " dry run" if dry_run else "")
    return res
