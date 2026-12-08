"""Peer card counts for a store database, read only, counts only (no text is printed).

    DB=postgresql://user:pass@host:port/db python scripts/card_counts.py

For each collection where a peer observes itself (one Sam user), one line:

    peer=<12-hex hash of workspace/peer> dreamed=yes|no card=yes|no entries=N
    closed_match=N closed_only=N

- dreamed: an omni dream completed for it (collections.internal_metadata.dream.last_dream_at).
- card: the peer card has at least one entry (peers.internal_metadata.peer_card).
- closed_match: card entries that a closed fact states (documents.valid_to set), by the rule of
  src/crud/card_staleness.card_entries_stating: a shared name or number, or two content words.
- closed_only: of those, entries that no current fact states: the stale entries.

Then a total line. Needs psycopg (the fork's environment has it). The rule below is a copy, so the
script runs without the fork's settings; tests_sam/test_card_counts.py checks the copy matches.
"""

from __future__ import annotations

import hashlib
import os
import re
import sys

_TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9'&.-]*")
_STOP = frozenset([
    "the", "and", "for", "with", "from", "that", "this", "they", "them", "their", "there", "has",
    "have", "had", "was", "were", "will", "would", "been", "being", "into", "onto", "about",
    "after", "before", "than", "then", "also", "just", "only", "very", "more", "most", "some",
    "any", "all", "each", "every", "not", "now", "still", "lives", "live", "lived", "works",
    "work", "worked", "working", "uses", "use", "used", "likes", "like", "prefers", "prefer",
    "wants", "want", "goes", "going", "said", "says", "user", "user's", "peer", "identity",
    "attribute", "relationship", "instruction", "name", "kind", "location", "employer", "job",
    "role", "partner", "aliases", "since", "until", "daily", "weekly", "usually", "often",
])  # fmt: skip


def _tokens(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for w in _TOKEN.findall(text or ""):
        low = w.lower().strip(".'")
        if len(low) >= 3 and low not in _STOP:
            out.setdefault(low, w)
    return out


def card_entries_stating(fact: str, card: list[str], peer: str = "") -> list[str]:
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


def counts(
    card: list[str], closed: list[str], current: list[str], peer: str
) -> tuple[int, int]:
    """(entries a closed fact states, of those the ones no current fact states)."""
    by_closed = {e for f in closed for e in card_entries_stating(f, card, peer)}
    by_current = {e for f in current for e in card_entries_stating(f, card, peer)}
    return len(by_closed), len(by_closed - by_current)


PEERS_SQL = """
SELECT c.tenant_id, c.workspace_name, c.observed,
       (c.internal_metadata -> 'dream' ->> 'last_dream_at') IS NOT NULL AS dreamed,
       CASE WHEN jsonb_typeof(p.internal_metadata -> 'peer_card') = 'array'
            THEN p.internal_metadata -> 'peer_card' ELSE '[]'::jsonb END AS card
FROM collections c
JOIN peers p ON p.tenant_id = c.tenant_id AND p.workspace_name = c.workspace_name AND p.name = c.observer
WHERE c.observer = c.observed
ORDER BY c.workspace_name, c.observed
"""
FACTS_SQL = """
SELECT content, valid_to IS NOT NULL AS closed FROM documents
WHERE tenant_id = %s AND workspace_name = %s AND observer = %s AND observed = %s AND deleted_at IS NULL
"""


def main() -> None:
    import psycopg

    dsn = os.environ.get("DB")
    if not dsn:
        sys.exit("set DB to the store's Postgres URL")
    totals = {
        "peers": 0,
        "dreamed": 0,
        "card": 0,
        "dreamed_card": 0,
        "entries": 0,
        "closed_match": 0,
        "closed_only": 0,
    }
    with psycopg.connect(dsn) as conn:
        conn.read_only = True
        rows = conn.execute(PEERS_SQL).fetchall()
        for tenant, ws, peer, dreamed, card in rows:
            card = [e for e in card if isinstance(e, str)]
            closed_match = closed_only = 0
            if card:
                facts = conn.execute(FACTS_SQL, (tenant, ws, peer, peer)).fetchall()
                closed_match, closed_only = counts(
                    card,
                    [c for c, x in facts if x],
                    [c for c, x in facts if not x],
                    peer,
                )
            tag = hashlib.sha1(f"{ws}/{peer}".encode()).hexdigest()[:12]
            print(
                f"peer={tag} dreamed={'yes' if dreamed else 'no'} card={'yes' if card else 'no'} "
                f"entries={len(card)} closed_match={closed_match} closed_only={closed_only}"
            )
            totals["peers"] += 1
            totals["dreamed"] += bool(dreamed)
            totals["card"] += bool(card)
            totals["dreamed_card"] += bool(dreamed and card)
            totals["entries"] += len(card)
            totals["closed_match"] += closed_match
            totals["closed_only"] += closed_only
    print("total " + " ".join(f"{k}={v}" for k, v in totals.items()))


if __name__ == "__main__":
    main()
