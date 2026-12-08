"""The peer card goes stale when supersede closes a fact the card states.

The card is written only in dreams, and a dream comes at most every 8 hours after 50 new
facts. So "ATTRIBUTE: Employer: Bakery" stayed on the card for as long as that took after the
person said they quit, and recall showed it beside the newer fact. Now each supersede pass
checks its closes against the card. A close whose old fact shares a name, a number or two words
with a card entry is recorded on the collection (``CARD_STALE_KEY``: [old id, new id] pairs),
and a ``card_refresh`` dream is queued. That dream is shown each ended fact with what replaced
it and told to fix the entries that state it; the pairs it was shown are cleared when it ends
without an error. Most closes touch nothing on the card and queue nothing.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from sqlalchemy import func, literal, select, update
from sqlalchemy.dialects.postgresql import JSONB

from src import models
from src.crud.lifecycle import live_document_row
from src.crud.peer_card import construct_peer_card_label
from src.dependencies import tracked_db

logger = logging.getLogger(__name__)

CARD_STALE_KEY = "card_stale"
CARD_STALE_MAX = 50  # pairs kept; the oldest go first
ENDED_SHOWN_MAX = 20  # ended facts shown to one card refresh

_TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9'&.-]*")
_STOP = frozenset(
    [
        "the",
        "and",
        "for",
        "with",
        "from",
        "that",
        "this",
        "they",
        "them",
        "their",
        "there",
        "has",
        "have",
        "had",
        "was",
        "were",
        "will",
        "would",
        "been",
        "being",
        "into",
        "onto",
        "about",
        "after",
        "before",
        "than",
        "then",
        "also",
        "just",
        "only",
        "very",
        "more",
        "most",
        "some",
        "any",
        "all",
        "each",
        "every",
        "not",
        "now",
        "still",
        "lives",
        "live",
        "lived",
        "works",
        "work",
        "worked",
        "working",
        "uses",
        "use",
        "used",
        "likes",
        "like",
        "prefers",
        "prefer",
        "wants",
        "want",
        "goes",
        "going",
        "said",
        "says",
        "user",
        "user's",
        "peer",
        "identity",
        "attribute",
        "relationship",
        "instruction",
        "name",
        "kind",
        "location",
        "employer",
        "job",
        "role",
        "partner",
        "aliases",
        "since",
        "until",
        "daily",
        "weekly",
        "usually",
        "often",
    ]
)


def _with_pairs(pairs: list[list[str]]) -> Any:
    return models.Collection.internal_metadata.op("||")(
        func.jsonb_build_object(CARD_STALE_KEY, literal(pairs, type_=JSONB))
    )


def _tokens(text: str) -> dict[str, str]:
    """Lower-cased content words of ``text``, each mapped to its original spelling."""
    out: dict[str, str] = {}
    for w in _TOKEN.findall(text or ""):
        low = w.lower().strip(".'")
        if len(low) >= 3 and low not in _STOP:
            out.setdefault(low, w)
    return out


def card_entries_stating(fact: str, card: list[str], peer: str = "") -> list[str]:
    """The card entries that state something the fact states: they share a name or a number
    (a word written with a capital or a digit in the fact, other than the peer's name), or two
    other content words. Cheap and loose on purpose: it only decides whether a card refresh
    looks at the card, and the refresh decides what to change."""
    ft = _tokens(fact)
    ft.pop(peer.lower(), None)
    hits: list[str] = []
    for entry in card:
        shared = ft.keys() & _tokens(entry).keys()
        strong = [
            w for w in shared if ft[w][0].isupper() or any(c.isdigit() for c in w)
        ]
        if strong or len(shared) >= 2:
            hits.append(entry)
    return hits


async def mark_card_stale(
    workspace_name: str, observer: str, observed: str, closes: list[tuple[str, str]]
) -> int:
    """Record the closes (closed id, closer id) whose old fact the card states, and queue a
    card refresh when there is any. Returns how many were recorded. Never raises: a failure
    here must not fail the supersede pass (it is logged, and the card waits for the next dream)."""
    if not closes:
        return 0
    try:
        return await _mark(workspace_name, observer, observed, closes)
    except Exception:
        logger.exception("card staleness check failed for %s/%s", observer, observed)
        return 0


async def _mark(
    workspace_name: str, observer: str, observed: str, closes: list[tuple[str, str]]
) -> int:
    D, P, Cn = models.Document, models.Peer, models.Collection
    tenant = models.scoped_tenant_id()
    async with tracked_db("card_stale.mark") as db:
        meta = await db.scalar(
            select(P.internal_metadata).where(
                P.tenant_id == tenant,
                P.workspace_name == workspace_name,
                P.name == observer,
            )
        )
        card = (meta or {}).get(
            construct_peer_card_label(observer=observer, observed=observed)
        ) or []
        if not card:
            return 0
        old_ids = sorted({old for old, _ in closes})
        content = dict(
            (
                await db.execute(
                    select(D.id, D.content).where(
                        D.tenant_id == tenant,
                        D.workspace_name == workspace_name,
                        D.id.in_(old_ids),
                    )
                )
            ).all()
        )
        stale = [
            [old, new]
            for old, new in closes
            if card_entries_stating(content.get(old, ""), card, observed)
        ]
        if not stale:
            return 0
        cn_meta = await db.scalar(
            select(Cn.internal_metadata)
            .where(
                Cn.tenant_id == tenant,
                Cn.workspace_name == workspace_name,
                Cn.observer == observer,
                Cn.observed == observed,
            )
            .with_for_update()
        )
        if cn_meta is None:
            return 0
        kept = [p for p in (cn_meta.get(CARD_STALE_KEY) or []) if p not in stale]
        merged = (kept + stale)[-CARD_STALE_MAX:]
        await db.execute(
            update(Cn)
            .where(
                Cn.tenant_id == tenant,
                Cn.workspace_name == workspace_name,
                Cn.observer == observer,
                Cn.observed == observed,
            )
            .values(internal_metadata=_with_pairs(merged))
        )
        await db.commit()
    from src.deriver.enqueue import enqueue_dream
    from src.schemas.configuration import DreamType

    await enqueue_dream(
        workspace_name,
        observer=observer,
        observed=observed,
        dream_type=DreamType.CARD_REFRESH,
        trigger_reason="card_fact_closed",
    )
    logger.info(
        "peer card of %s/%s states %d closed facts; card refresh queued",
        observer,
        observed,
        len(stale),
    )
    return len(stale)


async def load_ended(
    workspace_name: str, observer: str, observed: str
) -> tuple[list[list[str]], list[tuple[str, str]]]:
    """The recorded pairs (newest ENDED_SHOWN_MAX), and for each one still readable the ended
    fact's text and what replaced it (the closer's text, or "" when it is gone)."""
    D, Cn = models.Document, models.Collection
    tenant = models.scoped_tenant_id()
    async with tracked_db("card_stale.load", read_only=True) as db:
        meta = await db.scalar(
            select(Cn.internal_metadata).where(
                Cn.tenant_id == tenant,
                Cn.workspace_name == workspace_name,
                Cn.observer == observer,
                Cn.observed == observed,
            )
        )
        pairs: list[list[str]] = list((meta or {}).get(CARD_STALE_KEY) or [])[
            -ENDED_SHOWN_MAX:
        ]
        if not pairs:
            return [], []
        ids = sorted({i for p in pairs for i in p})
        text = dict(
            (
                await db.execute(
                    select(D.id, D.content).where(
                        D.tenant_id == tenant,
                        D.workspace_name == workspace_name,
                        D.id.in_(ids),
                        live_document_row(
                            workspace_name, peer_pair=(observer, observed)
                        ),
                    )
                )
            ).all()
        )
    return pairs, [(text[old], text.get(new, "")) for old, new in pairs if old in text]


async def clear_ended(
    workspace_name: str, observer: str, observed: str, shown: list[list[str]]
) -> None:
    """Remove the pairs a card refresh was shown; pairs recorded meanwhile stay."""
    if not shown:
        return
    Cn = models.Collection
    tenant = models.scoped_tenant_id()
    where: list[Any] = [
        Cn.tenant_id == tenant,
        Cn.workspace_name == workspace_name,
        Cn.observer == observer,
        Cn.observed == observed,
    ]
    async with tracked_db("card_stale.clear") as db:
        meta = await db.scalar(
            select(Cn.internal_metadata).where(*where).with_for_update()
        )
        if meta is None:
            return
        left = [p for p in (meta.get(CARD_STALE_KEY) or []) if p not in shown]
        await db.execute(
            update(Cn).where(*where).values(internal_metadata=_with_pairs(left))
        )
        await db.commit()
