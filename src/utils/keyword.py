"""Keyword scoring and rank fusion for hybrid recall (our fork).

Vector search misses what people name: a sponsor called Marcus, a drug, a town, a date.
Those words are rare in one person's history, so an exact word match is strong evidence,
and BM25 says how strong: a word that appears in 3 of a user's 900 facts outweighs one in
400. Postgres gives the words (``to_tsvector('english', ...)``: stemmed, stopwords dropped);
this module scores them against the user's own corpus, and fuses ranked lists with
reciprocal rank fusion so no single list's score scale dominates.

Everything here is pure and has no database access, so it is unit tested directly.
"""

from __future__ import annotations

import math
import re
from collections.abc import Hashable, Iterable, Mapping, Sequence
from typing import TypeVar

K = TypeVar("K", bound=Hashable)

# BM25 defaults from Robertson and Zaragoza; no reason to deviate for short texts.
BM25_K1 = 1.2
BM25_B = 0.75
# Reciprocal rank fusion constant from Cormack et al. (2009); damps the top ranks so
# agreement between lists beats one list's first place.
RRF_K = 60

_TSV_ITEM = re.compile(r"'((?:[^']|'')*)'(?::([0-9A-D,]+))?")


def parse_tsvector(text: str | None) -> dict[str, int]:
    """Lexeme -> term frequency from a tsvector's text form ("'sponsor':3,9 'call':1").
    A lexeme without positions (a stripped tsvector) counts once."""
    if not text:
        return {}
    out: dict[str, int] = {}
    for m in _TSV_ITEM.finditer(text):
        lexeme = m.group(1).replace("''", "'")
        positions = m.group(2)
        out[lexeme] = len(positions.split(",")) if positions else 1
    return out


def bm25_scores(
    query_lexemes: Iterable[str],
    docs: Mapping[K, Mapping[str, int]],
    *,
    corpus_size: int,
    avg_doc_len: float,
    doc_freq: Mapping[str, int],
) -> dict[K, float]:
    """BM25 of each doc for the query's lexemes (each counted once).

    ``docs`` maps an id to its lexeme frequencies. ``doc_freq`` holds, per lexeme, how many
    docs in the whole corpus contain it; ``corpus_size`` and ``avg_doc_len`` describe the
    corpus (doc length = distinct lexemes, which is what Postgres' length(tsvector) counts,
    so a doc's length and the corpus average use the same rule). Docs with no query lexeme
    score 0 and are left out.
    """
    terms = list(dict.fromkeys(query_lexemes))
    n = max(corpus_size, 1)
    avgdl = avg_doc_len if avg_doc_len > 0 else 1.0
    idf = {
        t: math.log((n - doc_freq.get(t, 0) + 0.5) / (doc_freq.get(t, 0) + 0.5) + 1.0)
        for t in terms
    }
    scores: dict[K, float] = {}
    for doc_id, tf_map in docs.items():
        dl = len(tf_map) or 1
        s = 0.0
        for t in terms:
            tf = tf_map.get(t, 0)
            if not tf:
                continue
            s += idf[t] * tf * (BM25_K1 + 1) / (tf + BM25_K1 * (1 - BM25_B + BM25_B * dl / avgdl))
        if s > 0:
            scores[doc_id] = s
    return scores


def ranked(scores: Mapping[K, float]) -> list[K]:
    """Ids by score, best first (ties keep insertion order)."""
    return [k for k, _ in sorted(scores.items(), key=lambda kv: -kv[1])]


def rrf(lists: Sequence[Sequence[K]], weights: Sequence[float] | None = None, k: int = RRF_K) -> dict[K, float]:
    """Reciprocal rank fusion: sum over lists of weight / (k + rank), rank from 1."""
    weights = weights or [1.0] * len(lists)
    out: dict[K, float] = {}
    for items, w in zip(lists, weights, strict=True):
        for rank, item in enumerate(items, start=1):
            out[item] = out.get(item, 0.0) + w / (k + rank)
    return out


_WORD = re.compile(r"[A-Za-z][A-Za-z'\-]{3,}")


def query_words(text: str, limit: int = 40) -> list[str]:
    """Distinct words of 4+ letters in ``text``, lower-cased, in order: the candidates for
    fuzzy matching. Short words are left out because one typo changes most of their
    trigrams, so any match would be noise."""
    seen: dict[str, None] = {}
    for m in _WORD.finditer(text or ""):
        seen.setdefault(m.group(0).lower().strip("'-"), None)
        if len(seen) >= limit:
            break
    return [w for w in seen if len(w) >= 4]


def fuzzy_candidates(word_lexemes: Mapping[str, str], doc_freq: Mapping[str, int], limit: int = 6) -> list[str]:
    """Query words worth a trigram search: words whose lexeme no doc contains (a typo, or a
    spelling the user's history does not use). Stopwords have no lexeme and are skipped.
    ``word_lexemes`` maps each query word to its lexeme ('' for a stopword)."""
    out = [w for w, lex in word_lexemes.items() if lex and doc_freq.get(lex, 0) == 0]
    return out[:limit]


def snippet(text: str, words: Iterable[str], width: int = 320) -> str:
    """At most ``width`` characters of ``text``: the head, or a window around the first
    query word it contains, with an ellipsis where cut. Whitespace is collapsed."""
    flat = " ".join((text or "").split())
    if len(flat) <= width:
        return flat
    low = flat.lower()
    hits = [low.find(w.lower()) for w in words if w and low.find(w.lower()) >= 0]
    start = 0
    if hits:
        start = max(0, min(hits) - width // 3)
    end = min(len(flat), start + width)
    start = max(0, end - width)
    out = flat[start:end].strip()
    return ("…" if start > 0 else "") + out + ("…" if end < len(flat) else "")
