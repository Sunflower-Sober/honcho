"""BM25, fuzzy candidates, reciprocal rank fusion and budget selection (hybrid recall)."""

import datetime as dt

from src.crud.hybrid_context import OFF, Item, approx_tokens, render, select_items
from src.utils import keyword as kw

REF = dt.datetime(2026, 3, 20, tzinfo=dt.UTC)


def test_parse_tsvector_counts_positions():
    assert kw.parse_tsvector("'call':1 'sponsor':3,9 'o''brien':4") == {"call": 1, "sponsor": 2, "o'brien": 1}
    assert kw.parse_tsvector("'stripped'") == {"stripped": 1}
    assert kw.parse_tsvector(None) == {}


def test_bm25_prefers_rare_words():
    docs = {
        "a": {"sponsor": 1, "marcus": 1},
        "b": {"feel": 1, "today": 1},
        "c": {"feel": 1, "tired": 1},
    }
    df = {"marcus": 1, "feel": 40}
    scores = kw.bm25_scores(["marcus", "feel"], docs, corpus_size=100, avg_doc_len=2, doc_freq=df)
    assert kw.ranked(scores)[0] == "a"
    assert scores["a"] > 3 * scores["b"]


def test_fuzzy_candidates_are_words_the_corpus_lacks():
    word_lex = {"marcuss": "marcuss", "sponsor": "sponsor", "about": ""}
    assert kw.fuzzy_candidates(word_lex, {"sponsor": 3}) == ["marcuss"]


def test_query_words_skips_short_words():
    assert kw.query_words("Did Marcuss call me? He is my sponsor") == ["marcuss", "call", "sponsor"]


def test_rrf_rewards_agreement_over_one_first_place():
    fused = kw.rrf([["x", "y", "z"], ["y", "z"], ["y"]])
    assert kw.ranked(fused) == ["y", "z", "x"]
    weighted = kw.rrf([["x"], ["y"]], [1.0, 0.5])
    assert weighted["x"] == 2 * weighted["y"]


def test_snippet_centres_on_the_match():
    text = "filler " * 100 + "Marcus said call me" + " filler" * 100
    s = kw.snippet(text, ["marcus"], width=80)
    assert "Marcus said call me" in s and s.startswith("…") and s.endswith("…")
    assert len(s) <= 82


def fact(i: str, score: float, said: str, text: str, valid_to: str | None = None, sup: str | None = None) -> Item:
    t = dt.datetime.fromisoformat(said).replace(tzinfo=dt.UTC)
    vt = dt.datetime.fromisoformat(valid_to).replace(tzinfo=dt.UTC) if valid_to else None
    return Item("fact", i, text, t, score, vt, sup)


def test_selection_follows_score_and_budget():
    facts = [fact(f"f{i}", 1.0 - i / 10, f"2026-03-0{i + 1}", f"u-1 fact number {i}") for i in range(5)]
    budget = approx_tokens(render(facts[:2], REF, "u-1", OFF)) + 1  # the selection costs bare lines
    chosen = select_items(facts, [], budget, REF, "u-1")
    assert [c.id for c in chosen] == ["f0", "f1"]


def test_superseded_fact_brings_its_successor_and_renders_as_history():
    old = fact("old", 0.9, "2026-01-05", "u-1 works at the call centre", valid_to="2026-03-04", sup="new")
    new = fact("new", 0.0, "2026-03-04", "u-1 started a job at the bakery")
    other = fact("x", 0.5, "2026-02-01", "u-1 likes running")
    chosen = select_items([old, new, other], [], 1000, REF)
    assert [c.id for c in chosen] == ["old", "new", "x"]
    out = render(chosen, REF, "u-1", OFF)
    assert out.splitlines() == [
        "Current facts (date said):",
        "- [2026-02-01, 6 weeks ago] u-1 likes running",
        "- [2026-03-04, 16 days ago] u-1 started a job at the bakery",
        "Earlier facts, no longer current (date said to date replaced):",
        "- [2026-01-05 to 2026-03-04] u-1 works at the call centre",
    ]


def test_messages_render_last_with_age():
    msg = Item("message", "m1", "my sponsor Marcus called", dt.datetime(2026, 3, 19, tzinfo=dt.UTC), 0.3)
    out = render(select_items([], [msg], 100, REF), REF, "u-1")
    assert out == 'Past messages from u-1:\n- [2026-03-19, yesterday] "my sponsor Marcus called"'


def test_message_cited_by_a_kept_fact_is_skipped():
    f = fact("f1", 0.9, "2026-03-01", "u-1 has a sponsor named Marcus")
    cited = Item("message", "m1", "my sponsor is Marcus", dt.datetime(2026, 3, 1, tzinfo=dt.UTC), 0.5,
                 cited_by=frozenset({"f1"}))
    other = Item("message", "m2", "Marcus called", dt.datetime(2026, 3, 2, tzinfo=dt.UTC), 0.4)
    assert [i.id for i in select_items([f], [cited, other], 1000, REF)] == ["f1", "m2"]


def test_related_fact_in_other_words_beats_incidental_word_matches():
    """A fact that means what the query means but shares none of its words (the vector's
    2nd pick) must outrank facts that only share a common word with a long chat message."""
    from src.crud import hybrid_context as hc

    related = "f-related"
    noise = [f"f-noise-{i}" for i in range(10)]
    named = "f-named"  # shares a rare name with the query: strong keyword evidence
    vector = ["f-top", related, *[f"f-v{i}" for i in range(27)], *noise, named]
    bm25 = {named: 9.0, **{n: 1.2 - i * 0.01 for i, n in enumerate(noise)}}
    order = kw.ranked(hc.fuse(vector, bm25, [], recent=noise[:5]))
    assert order.index(related) < min(order.index(n) for n in noise)
    assert order.index(related) <= 2
    assert order.index(named) < min(order.index(n) for n in noise)
