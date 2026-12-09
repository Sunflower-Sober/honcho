"""Recall reads stored full-text vectors and makes fewer round trips, against a real database.

- content_tsv holds to_tsvector('english', content) on every insert and content update,
  for messages and conclusions (trigger, revision c4e7a1d9b3f6).
- The fuzzy statement over all rare words returns what the per-word loop returned.
- The lexeme statement returns what the two statements returned.
- BoundedSession sends set_config only when the cap set before would let a statement run
  past the deadline, and the cap never exceeds the time left.
- The server's statement_timeout is read once per process.
"""

import asyncio
import time
from typing import Any

import pytest
from nanoid import generate as generate_nanoid
from sqlalchemy import Text, cast, event, func, literal, select, text, update
from sqlalchemy.engine import Engine
from sqlalchemy.ext.asyncio import AsyncSession

from src import models
from src.config import settings
from src.crud import hybrid_context as hc
from src.utils import keyword as kw
from src.utils import search as search_module
from src.utils.search import BoundedSession, search_db

CONTENTS = [
    "Synthetic note about the sponsor call on Tuesday",
    "Another synthetic line: naltrexone dose went up",
    "The synthetic sponsor said to keep going to meetings",
    "Nothing relevant here at all",
]


async def _store(db: AsyncSession) -> str:
    ws = str(generate_nanoid())
    db.add(models.Workspace(name=ws))
    await db.flush()
    db.add(models.Peer(name="u", workspace_name=ws))
    db.add(models.Session(name="chat", workspace_name=ws))
    await db.flush()
    db.add(models.Collection(workspace_name=ws, observer="u", observed="u"))
    for i, c in enumerate(CONTENTS):
        db.add(models.Message(workspace_name=ws, session_name="chat", peer_name="u", content=c,
                              seq_in_session=i + 1))
        db.add(models.Document(workspace_name=ws, observer="u", observed="u", session_name="chat",
                               content=c, level="explicit"))
    await db.commit()
    return ws


@pytest.mark.asyncio
async def test_content_tsv_is_filled_on_insert_and_on_content_update(db_session: AsyncSession):
    ws = await _store(db_session)
    for model in (models.Message, models.Document):
        same = await db_session.scalar(
            select(func.bool_and(model.content_tsv == func.to_tsvector("english", model.content)))
            .where(model.workspace_name == ws)
        )
        assert same is True, model.__name__
        await db_session.execute(
            update(model).where(model.workspace_name == ws).values(content="a changed synthetic text")
        )
        tsv = await db_session.scalar(
            select(cast(model.content_tsv, Text)).where(model.workspace_name == ws).limit(1)
        )
        assert set(kw.parse_tsvector(tsv)) == {"chang", "synthet", "text"}, model.__name__


async def _fuzzy_per_word(db: AsyncSession, ws: str, words: list[str]) -> dict[str, float]:
    """The per-word loop that _fuzzy_order replaced: each id's best similarity. Ties are cut
    on id in the "C" collation, as _fuzzy_order cuts them; the database's default collation
    orders "-", "_" and case differently, so a tie at the FUZZY_TOP cut could keep another id."""
    D = models.Document
    best: dict[str, float] = {}
    for word in words:
        sim = func.word_similarity(literal(word), D.content)
        rows = (await db.execute(
            select(D.id, sim)
            .where(D.workspace_name == ws, literal(word).op("<%")(D.content), sim >= hc.FUZZY_MIN_SIMILARITY)
            .order_by(sim.desc(), D.id.collate("C")).limit(hc.FUZZY_TOP)
        )).all()
        for rid, s in rows:
            best[str(rid)] = max(best.get(str(rid), 0.0), float(s))
    return best


@pytest.mark.asyncio
async def test_fuzzy_statement_matches_the_per_word_loop(db_session: AsyncSession):
    ws = await _store(db_session)
    D = models.Document
    words = ["sponser", "naltrexon", "meetngs", "zzzzqq"]
    got = await hc._fuzzy_order(db_session, D.id, D.content, [D.workspace_name == ws], words)
    assert got, "the misspelt words should match"
    best = await _fuzzy_per_word(db_session, ws, words)
    # Same ids, best score first. Ids with equal scores may come in any order between
    # them, so the check is on (score, id) pairs, not on positions.
    assert sorted(got) == sorted(best)
    scores = [best[i] for i in got]
    assert scores == sorted(scores, reverse=True)
    assert await hc._fuzzy_order(db_session, D.id, D.content, [D.workspace_name == ws], []) == []


@pytest.mark.asyncio
async def test_lexemes_in_one_statement_match_the_two_statements(db_session: AsyncSession):
    query = "Did my sponsor call about the meetings on Tuesday?"
    words = kw.query_words(query)
    lexemes, word_lex = await hc._lexemes(db_session, query, words)
    q_tsv = await db_session.scalar(select(cast(func.to_tsvector("english", query), Text)))
    assert lexemes == list(kw.parse_tsvector(q_tsv))
    rows = (await db_session.execute(
        text("SELECT w, strip(to_tsvector('english', w))::text FROM unnest(CAST(:w AS text[])) AS w"),
        {"w": words},
    )).all()
    expected = {w: (list(kw.parse_tsvector(t)) or [""])[0] for w, t in rows}
    assert word_lex == expected
    assert list(word_lex) == words  # word order kept: fuzzy candidates are taken in it
    assert await hc._lexemes(db_session, "the a", []) == ([], {})


@pytest.mark.asyncio
async def test_recall_ranks_with_the_stored_vectors(db_session: AsyncSession):
    ws = await _store(db_session)
    out = await hc.hybrid_peer_context(ws, observer="u", observed="u", query="sponsor naltrexone",
                                       embedding=None, skip_recent_messages=0)
    assert "sponsor call" in out and "naltrexone dose" in out


def _ms(shown: Any) -> int:
    """current_setting('statement_timeout') ("1233ms", "2s", "0") in ms."""
    shown = str(shown)
    if shown.endswith("ms"):
        return int(shown[:-2])
    if shown.endswith("min"):
        return int(shown[:-3]) * 60_000
    if shown.endswith("s"):
        return int(shown[:-1]) * 1000
    return int(shown)


class _Trips:
    """Counts statements on the engine by kind."""

    def __init__(self) -> None:
        self.sets = 0
        self.settings_reads = 0
        self.other = 0

    def __call__(self, _c: Any, _cur: Any, statement: str, *_a: Any) -> None:
        if "set_config" in statement:
            self.sets += 1
        elif "pg_settings" in statement:
            self.settings_reads += 1
        else:
            self.other += 1


@pytest.mark.asyncio
async def test_bounded_session_shares_one_set_config_and_never_caps_past_the_deadline(
    monkeypatch: pytest.MonkeyPatch,
):
    trips = _Trips()
    event.listen(Engine, "before_cursor_execute", trips)
    try:
        async with search_db("test.trips", budget_ms=20_000) as raw:
            db = BoundedSession(raw)
            deadline = raw.info[search_module._SEARCH_DEADLINE]  # pyright: ignore[reportPrivateUsage]
            for _ in range(8):
                left_ms = (deadline - time.monotonic()) * 1000  # before the statement starts
                shown = await db.scalar(text("SELECT current_setting('statement_timeout')"))
                assert _ms(shown) <= left_ms
        assert trips.sets == 1, "eight quick statements share the first set_config"
        assert trips.other == 8

        # Past the slack, a new set_config caps the statement at what is left.
        monkeypatch.setattr(search_module, "ARM_SLACK_MS", 100)
        trips.sets = 0
        async with search_db("test.trips", budget_ms=2_000) as raw:
            db = BoundedSession(raw)
            await db.execute(text("SELECT 1"))
            await asyncio.sleep(0.15)
            deadline = raw.info[search_module._SEARCH_DEADLINE]  # pyright: ignore[reportPrivateUsage]
            left_ms = (deadline - time.monotonic()) * 1000
            shown = await db.scalar(text("SELECT current_setting('statement_timeout')"))
            assert _ms(shown) <= left_ms
        assert trips.sets == 2
    finally:
        event.remove(Engine, "before_cursor_execute", trips)


@pytest.mark.asyncio
async def test_a_bounded_statement_still_stops_at_the_deadline(monkeypatch: pytest.MonkeyPatch):
    from src.exceptions import SearchTimeoutError

    with pytest.raises(SearchTimeoutError):
        async with search_db("test.trips", budget_ms=600) as raw:
            db = BoundedSession(raw)
            await db.execute(text("SELECT pg_sleep(0.35)"))
            await db.execute(text("SELECT pg_sleep(0.35)"))


@pytest.mark.asyncio
async def test_server_timeout_is_read_once_per_process(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(search_module, "_server_timeout_ms", None)
    monkeypatch.setattr(settings.DB, "SEARCH_STATEMENT_TIMEOUT_MS", 5_000)
    trips = _Trips()
    event.listen(Engine, "before_cursor_execute", trips)
    try:
        for _ in range(3):
            async with search_db("test.trips"):
                pass
    finally:
        event.remove(Engine, "before_cursor_execute", trips)
    assert trips.settings_reads == 1


@pytest.mark.asyncio
async def test_rows_waiting_for_the_backfill_rank_the_same_and_the_backfill_fills_them(
    db_session: AsyncSession,
):
    """Rows written before the trigger have content_tsv NULL: recall computes their vector
    (same result), and scripts/backfill_content_tsv.py fills them."""
    import psycopg

    from scripts import backfill_content_tsv as bf

    ws = await _store(db_session)
    before = await hc.hybrid_peer_context(ws, observer="u", observed="u", query="sponsor naltrexone",
                                          embedding=None, skip_recent_messages=0)
    for model in (models.Message, models.Document):
        # setting content_tsv alone does not fire the trigger (UPDATE OF content)
        await db_session.execute(update(model).where(model.workspace_name == ws).values(content_tsv=None))
    await db_session.commit()
    assert await hc.hybrid_peer_context(ws, observer="u", observed="u", query="sponsor naltrexone",
                                        embedding=None, skip_recent_messages=0) == before

    url = db_session.get_bind().url.set(drivername="postgresql").render_as_string(hide_password=False)
    with psycopg.connect(url, autocommit=True) as conn:
        assert bf.fill(conn, settings.DB.SCHEMA, "messages", 2, 0.0) >= len(CONTENTS)
        assert bf.fill(conn, settings.DB.SCHEMA, "documents", 2, 0.0) >= len(CONTENTS)
        assert bf.fill(conn, settings.DB.SCHEMA, "documents", 2, 0.0) == 0  # a rerun has nothing to do
    for model in (models.Message, models.Document):
        same = await db_session.scalar(
            select(func.bool_and(model.content_tsv == func.to_tsvector("english", model.content)))
            .where(model.workspace_name == ws)
        )
        assert same is True, model.__name__


@pytest.mark.asyncio
async def test_tied_rows_come_back_in_id_order(db_session: AsyncSession):
    """Rows with equal scores (same text) are ranked by id, so a recall does not depend on the plan."""
    ws = str(generate_nanoid())
    db_session.add(models.Workspace(name=ws))
    await db_session.flush()
    db_session.add(models.Peer(name="u", workspace_name=ws))
    db_session.add(models.Session(name="chat", workspace_name=ws))
    await db_session.flush()
    db_session.add(models.Collection(workspace_name=ws, observer="u", observed="u"))
    for _ in range(14):
        db_session.add(models.Document(workspace_name=ws, observer="u", observed="u", session_name="chat",
                                       content="Synthetic sponsor meeting on Tuesday", level="explicit"))
    await db_session.commit()
    D = models.Document
    # byte order (COLLATE "C"), not the database collation: the member pack orders ids the same way
    ids = list((await db_session.execute(select(D.id).where(D.workspace_name == ws).order_by(D.id.collate("C")))).scalars())
    assert ids == sorted(ids)
    where = [D.workspace_name == ws]
    fuzzy = await hc._fuzzy_order(db_session, D.id, D.content, where, ["sponser"])
    assert fuzzy == ids[: hc.FUZZY_TOP]
    lexemes, word_lex = await hc._lexemes(db_session, "sponsor", ["sponsor"])
    scores, _ = await hc._keyword_ranks(db_session, D.id, D.content, hc.stored_tsv(D), where, lexemes, word_lex)
    assert hc.strong_keyword_order(scores) == ids[: hc.BM25_TOP]
