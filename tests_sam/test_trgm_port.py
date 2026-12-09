"""The pure-Python pg_trgm port against values taken from PostgreSQL 17 (pgvector/pgvector:pg17, en_US.utf8)."""

import struct

import pytest

from src.utils import trgm

# (word, text, word_similarity(word, text), word <% text) as Postgres returned them.
PG_CASES = [
    ("word", "two words", 0.8, True),
    ("word", "words", 0.8, True),
    ("smoke", "I smoked a cigarette", 0.8333333, True),
    ("cigarete", "cigarettes are bad", 0.7777778, True),
    ("craving", "my cravings were bad today", 0.875, True),
    ("quiting", "Quitting is hard!!", 0.7, True),
    ("nicotne", "nicotine pouches", 0.625, True),
    ("relaps", "relapsed again yesterday", 0.85714287, True),
    ("anxity", "anxiety and stress", 0.5714286, False),
    ("wellbutrin", "Started Wellbutrin 150mg", 1, True),
    ("cafe", "café au lait", 0.6, True),
    ("café", "Café", 1, True),
    ("naive", "naïve question", 0.33333334, False),
    ("istanbul", "İstanbul trip", 1, True),
    ("σοφια", "ΣΟΦΙΑ", 1, True),
    ("strasse", "Straße", 0.5, False),
    ("dont", "I don't know", 0.6, True),
    ("don't", "dont", 0.5, False),
    ("im", "I'm fine", 0.33333334, False),
    ("thanks", "thx thanks thanksss", 1, True),
    ("week", "weekend weeks week", 1, True),
    ("coffee", "☕coffee😀", 1, True),
    ("vape", "no vaping 🚭 since 3pm", 0.6, True),
    ("sobriety", "90 days of sobriety 🎉", 1, True),
    ("abc", "xyz", 0, False),
    ("ab", "ab", 1, True),
    ("a", "a", 1, True),
    ("", "", 0, False),
    ("word", "", 0, False),
    ("", "word", 0, False),
    ("zyn", "ZYN pouches", 1, True),
    ("gym", "going to the gym at 6am", 1, True),
    ("therapist", "my therapists' office", 0.9, True),
    ("quit", "quit quit quit quit", 1, True),
    ("sad", "s a d", 0.25, False),
    ("smoking", "smokingsmoking smoking", 1, True),
    ("two words", "words two", 1, True),
    ("happy", "unhappy happiness happy", 1, True),
    ("dinner", "dinner—then bed", 1, True),
    ("mother", "mom ❤️ mother’s day", 1, True),
    ("привет", "Привет, как дела", 1, True),
    ("東京", "東京に行く", 0.6666667, True),
    ("relapse", "Relapse... relapse? RELAPSE!", 1, True),
]


def _f32(x: float) -> float:
    return struct.unpack("f", struct.pack("f", x))[0]


@pytest.mark.parametrize(("word", "text", "expected", "op"), PG_CASES)
def test_word_similarity_matches_postgres(word, text, expected, op):
    # Postgres prints the shortest decimal that reads back as the same float4.
    assert trgm.word_similarity(word, text) == _f32(expected)
    assert trgm.word_similarity(word, trgm.prepare(text)) == _f32(expected)
    assert trgm.word_similarity_op(word, text) is op


def test_docs_example():
    assert _f32(trgm.word_similarity("word", "two words")) == _f32(0.8)


def test_show_trgm_matches_postgres():
    # SELECT show_trgm('héllo wörld 😀 ab İx')
    assert trgm.trigrams("héllo wörld 😀 ab İx") == {
        "0x81c9a7",
        "0x8fa667",
        "0xb67cb8",
        "0xc04ec8",
        "0xdc85af",
        "  a",
        "  h",
        "  i",
        "  w",
        " ab",
        " ix",
        "0x4f6625",
        "ab ",
        "ix ",
        "ld ",
        "llo",
        "lo ",
        "rld",
    }
    # SELECT show_trgm('cat')
    assert trgm.trigrams("cat") == {"  c", " ca", "at ", "cat"}
    assert trgm.trigrams("") == set()
    assert trgm.trigrams("!!! 😀 …") == set()


def test_words_split_and_lowercase_like_pg_trgm():
    assert trgm.words("I'm OK—İstanbul, ΣΟΦΙΑ's café 😀 3pm") == [
        "i",
        "m",
        "ok",
        "istanbul",
        "σοφια",
        "s",
        "café",
        "3pm",
    ]


def test_threshold_is_float4_default():
    assert _f32(0.6) == trgm.WORD_SIMILARITY_THRESHOLD
    assert trgm.WORD_SIMILARITY_THRESHOLD > 0.6


def test_padded_words_is_the_padded_word_list():
    """padded_words (the fast filter text) equals the words pg_trgm pads, for ASCII and not."""
    import random

    rng = random.Random(3)
    for alpha in ["abcXYZ09 .,'-_éİßü!?\n\t", "".join(chr(i) for i in range(128))]:
        for _ in range(20000):
            t = "".join(rng.choice(alpha) for _ in range(rng.randint(0, 40)))
            assert trgm.padded_words(t) == "".join("  " + w + " " for w in trgm.words(t)), repr(t)
