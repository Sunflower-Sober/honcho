"""The supersede judge sees every copy of an old value and the peer's own words."""

import math
from typing import Any

from nanoid import generate as generate_nanoid
from sqlalchemy.ext.asyncio import AsyncSession

from src import models
from src.crud import temporal_facts as T
from tests.crud.test_temporal_lease import (  # noqa: F401 - fixtures
    DIM,
    add_fact,
    closed_by,
    llm,
    make_collection,
    no_attempt_pauses,
    prompts,
    unit,
)


def tilted(a: float, b: float) -> list[float]:
    """Axis 0 turned by `a` towards axis 1, then that turn tilted by `b` towards axis 2."""
    v = [0.0] * DIM
    v[0] = math.cos(a)
    v[1] = math.sin(a) * math.cos(b)
    v[2] = math.sin(a) * math.sin(b)
    return v


async def run_once(ws: str, o: str, u: str) -> T.TemporalResult:
    token = await T.take_lease(ws, o, u)
    assert token
    try:
        return await T.apply_temporal(ws, observer=o, observed=u, lease=token)
    finally:
        await T.release_lease(ws, o, u, token)


async def test_every_copy_of_a_candidate_reaches_the_judge_and_closes(
        db_session: AsyncSession, llm: dict[str, Any], prompts: list[Any]):
    ws, o, u = await make_collection(db_session)
    # Three unrelated facts nearer to the new one than the old value fill the vector slots but one.
    for k in range(3):
        await add_fact(db_session, ws, f"filler{k} quokka{k}", unit(0, 0.3, j=3 + k), processed=True)
    old = await add_fact(db_session, ws, "brindlewick barista job", tilted(0.5, 0.0), processed=True)
    # The same value in other words: 0.006 from the old row, but fifth nearest to the new fact.
    copy = await add_fact(db_session, ws, "employer named Brindlewick Coffee", tilted(0.52, 0.1), processed=True)
    # Near the new fact as well, but no copy of the old row (0.2 away from it): not added.
    other = await add_fact(db_session, ws, "manager Odile", tilted(0.52, 1.5), processed=True)
    new = await add_fact(db_session, ws, "works at Bramblefen", unit(0), processed=False)
    await db_session.commit()

    def close_all_olds():
        judged, olds = prompts[-1]
        ids = [x.id for x in olds]
        assert copy in ids and old in ids and other not in ids
        return T.SupersedeOutput(closes=[T.SupersedeChoice(new=1, old=[ids.index(old) + 1, ids.index(copy) + 1])])

    llm["behaviour"] = close_all_olds
    r = await run_once(ws, o, u)
    assert r.closed == 2
    assert await closed_by(db_session, old) == new
    assert await closed_by(db_session, copy) == new


async def test_the_judge_sees_the_peers_own_words_not_other_peers(
        db_session: AsyncSession, llm: dict[str, Any], prompts: list[Any]):
    ws, o, u = await make_collection(db_session)
    db_session.add(models.Peer(name="sam", workspace_name=ws))
    session = models.Session(name=str(generate_nanoid()), workspace_name=ws)
    db_session.add(session)
    await db_session.flush()
    said = models.Message(session_name=session.name, workspace_name=ws, peer_name=u, seq_in_session=1,
                          content="it's actually Tansyfold Bakery I stop at, I said Brindlewick by mistake")
    coach = models.Message(session_name=session.name, workspace_name=ws, peer_name="sam", seq_in_session=2,
                           content="Which bakery is it?")
    db_session.add_all([said, coach])
    await db_session.flush()
    await add_fact(db_session, ws, "user stops at Brindlewick Bakery", unit(0, 0.3), processed=True)
    new = await add_fact(db_session, ws, "user stops at Tansyfold Bakery", unit(0), processed=False)
    for m in (said, coach):
        db_session.add(models.ConclusionSourceMessage(conclusion_id=new, message_id=m.public_id, workspace_name=ws))
    await db_session.commit()

    texts: list[str] = []

    def look():
        judged, olds = prompts[-1]
        texts.append(T.supersede_prompt(u, judged, olds))
        return T.SupersedeOutput(closes=[])

    llm["behaviour"] = look
    await run_once(ws, o, u)
    assert "I said Brindlewick by mistake" in texts[0]
    assert "Which bakery" not in texts[0]



async def cite(db_session: AsyncSession, ws: str, u: str, fact: str, words: str) -> None:
    """The peer's message the fact cites (the judge's source)."""
    session = models.Session(name=str(generate_nanoid()), workspace_name=ws)
    db_session.add(session)
    await db_session.flush()
    m = models.Message(session_name=session.name, workspace_name=ws, peer_name=u, seq_in_session=1, content=words)
    db_session.add(m)
    await db_session.flush()
    db_session.add(models.ConclusionSourceMessage(conclusion_id=fact, message_id=m.public_id, workspace_name=ws))


async def _dated_correction(db_session: AsyncSession, llm: dict[str, Any], prompts: list[Any], reason: str):
    """P (stored): moved two years ago. R (new): 'actually three years ago', which the time rule
    alone reads as history about a time before P (R would be closed by P)."""
    import datetime as dt

    from sqlalchemy import update

    ws, o, u = await make_collection(db_session)
    p = await add_fact(db_session, ws, "user moved to Leeds two years ago", unit(0, 0.3), processed=True)
    await db_session.execute(update(models.Document).where(models.Document.id == p).values(
        valid_from=dt.datetime.now(dt.UTC) - dt.timedelta(days=730)))
    r = await add_fact(db_session, ws, "user actually moved to Leeds three years ago", unit(0), processed=False)
    await cite(db_session, ws, u, r, "sorry, it was three years ago I moved to Leeds, not two")
    await db_session.commit()

    def close_p():
        judged, olds = prompts[-1]
        o_at = [i + 1 for i, x in enumerate(olds) if x.id == p]
        return T.SupersedeOutput(closes=[T.SupersedeChoice(new=1, old=o_at, reason=reason)])

    llm["behaviour"] = close_p
    await run_once(ws, o, u)
    return p, r, await closed_by(db_session, p), await closed_by(db_session, r)


async def test_a_dated_correction_marked_corrected_closes_the_value_it_corrects(
        db_session: AsyncSession, llm: dict[str, Any], prompts: list[Any]):
    p, r, p_closer, r_closer = await _dated_correction(db_session, llm, prompts, "corrected")
    assert p_closer == r and r_closer is None


async def test_without_the_mark_the_time_rule_still_reads_it_as_history(
        db_session: AsyncSession, llm: dict[str, Any], prompts: list[Any]):
    p, r, p_closer, r_closer = await _dated_correction(db_session, llm, prompts, "changed")
    assert r_closer == p and p_closer is None


async def _judged_pair(db_session: AsyncSession, llm: dict[str, Any], prompts: list[Any], *, old_text: str,
                       old_dated: bool, old_said_after: bool, new_text: str, reason: str, new_vec: list[float] | None = None,
                       words: str | None = None):
    """One stored OLD row and one NEW row; the judge closes OLD by NEW with `reason`."""
    import datetime as dt

    from sqlalchemy import update

    ws, o, u = await make_collection(db_session)
    old = await add_fact(db_session, ws, old_text, unit(0, 0.3), processed=True)
    now = dt.datetime.now(dt.UTC)
    values: dict[str, Any] = {}
    if old_dated:
        values["valid_from"] = now - dt.timedelta(days=730)
    if old_said_after:
        values["recorded_at"] = now
    if values:
        await db_session.execute(update(models.Document).where(models.Document.id == old).values(**values))
    new = await add_fact(db_session, ws, new_text, new_vec or unit(0), processed=False,
                         age_min=60 if old_said_after else 0)
    if words:
        await cite(db_session, ws, u, new, words)
    await db_session.commit()

    def close_old():
        judged, olds = prompts[-1]
        return T.SupersedeOutput(closes=[T.SupersedeChoice(
            new=1, old=[i + 1 for i, x in enumerate(olds) if x.id == old], reason=reason)])

    llm["behaviour"] = close_old
    await run_once(ws, o, u)
    return old, new, await closed_by(db_session, old), await closed_by(db_session, new)


async def test_a_current_fact_stays_open_although_the_judge_calls_a_dated_past_fact_a_correction(
        db_session: AsyncSession, llm: dict[str, Any], prompts: list[Any]):
    """York is current (not dated to the past): 'lived in Leeds three years ago' is history whatever
    the label; the structure does not allow a correction."""
    old, new, old_closer, new_closer = await _judged_pair(
        db_session, llm, prompts, old_text="user lives in York", old_dated=False, old_said_after=False,
        new_text="user lived in Leeds three years ago", reason="corrected")
    assert old_closer is None and new_closer == old


async def test_the_mark_is_ignored_when_the_old_value_was_said_after_the_correction(
        db_session: AsyncSession, llm: dict[str, Any], prompts: list[Any]):
    old, new, old_closer, new_closer = await _judged_pair(
        db_session, llm, prompts, old_text="user moved to Leeds two years ago", old_dated=True, old_said_after=True,
        new_text="user actually moved to Leeds three years ago", reason="corrected")
    assert old_closer is None and new_closer == old  # a later-said fact is never closed by an earlier one


async def test_a_swapped_pair_drops_the_mark(db_session: AsyncSession, llm: dict[str, Any], prompts: list[Any]):
    """The judge names the earlier row as NEW and a later row of the same run as OLD, marked
    corrected. The pair turns round (the later row is NEW) and the time rule decides alone."""
    ws, o, u = await make_collection(db_session)
    await add_fact(db_session, ws, "user visited Leeds once", unit(0, 0.35), processed=True)  # a's candidate
    a = await add_fact(db_session, ws, "user moved to Leeds two years ago", unit(0, 0.3), processed=False, age_min=20)
    b = await add_fact(db_session, ws, "user actually moved to Leeds three years ago", unit(0, 0.2), processed=False,
                       age_min=10)
    await add_fact(db_session, ws, "user likes living in Leeds", unit(0), processed=False)
    await db_session.commit()

    def a_corrects_b():
        judged, olds = prompts[-1]
        at = {p.id: i + 1 for i, p in enumerate(judged)}
        return T.SupersedeOutput(closes=[T.SupersedeChoice(
            new=at[a], old=[i + 1 for i, x in enumerate(olds) if x.id == b], reason="corrected")])

    llm["behaviour"] = a_corrects_b
    await run_once(ws, o, u)
    # turned round: b is NEW, a is OLD; unmarked, b (about an earlier time) is history closed by a
    assert await closed_by(db_session, b) == a and await closed_by(db_session, a) is None


async def test_a_near_copy_in_another_role_is_shown_but_stays_open_unless_the_judge_names_it(
        db_session: AsyncSession, llm: dict[str, Any], prompts: list[Any]):
    ws, o, u = await make_collection(db_session)
    for k in range(3):
        await add_fact(db_session, ws, f"filler{k} quokka{k}", unit(0, 0.3, j=3 + k), processed=True)
    sponsor = await add_fact(db_session, ws, "sponsor is Mags", tilted(0.5, 0.0), processed=True)
    sister = await add_fact(db_session, ws, "sister is named Mags", tilted(0.52, 0.1), processed=True)
    new = await add_fact(db_session, ws, "sponsor is Delphine", unit(0), processed=False)
    await db_session.commit()

    def close_sponsor_only():
        judged, olds = prompts[-1]
        ids = [x.id for x in olds]
        assert sister in ids  # within 0.15 of a candidate: the judge sees it
        return T.SupersedeOutput(closes=[T.SupersedeChoice(new=1, old=[ids.index(sponsor) + 1])])

    llm["behaviour"] = close_sponsor_only
    await run_once(ws, o, u)
    assert await closed_by(db_session, sponsor) == new
    assert await closed_by(db_session, sister) is None


async def test_a_dated_current_fact_stays_open_beside_a_separate_earlier_event_marked_corrected(
        db_session: AsyncSession, llm: dict[str, Any], prompts: list[Any]):
    """'sober for two years' is dated (valid_from two years back) and current; 'had a drink three
    years ago' is a separate, earlier event, not a restatement (a correction is within
    RESTATE_MAX_DISTANCE), so the label does not close it."""
    old, new, old_closer, new_closer = await _judged_pair(
        db_session, llm, prompts, old_text="user has been sober for two years", old_dated=True,
        old_said_after=False, new_text="user had a drink three years ago", reason="corrected",
        new_vec=unit(0, math.acos(1 - 0.30), j=2))
    assert old_closer is None and new_closer == old


def test_restate_distance_separates_corrections_from_separate_periods():
    assert T.correction_closes_old(unit(0), unit(0, math.acos(1 - 0.08)))
    assert not T.correction_closes_old(unit(0), unit(0, math.acos(1 - 0.25)))
    assert not T.correction_closes_old(None, unit(0))


async def test_a_refused_corrected_label_is_logged_with_its_distance_and_no_text(
        db_session: AsyncSession, llm: dict[str, Any], prompts: list[Any], caplog: Any):
    import logging

    caplog.set_level(logging.INFO, logger="src.crud.temporal_facts")
    old, new, old_closer, new_closer = await _judged_pair(
        db_session, llm, prompts, old_text="user has been sober for two years", old_dated=True,
        old_said_after=False, new_text="user had a drink three years ago", reason="corrected",
        new_vec=unit(0, math.acos(1 - 0.30), j=2))
    lines = [r.getMessage() for r in caplog.records if "corrected label refused" in r.getMessage()]
    assert len(lines) == 1 and "distance 0.33" in lines[0]
    assert "sober" not in lines[0] and "drink" not in lines[0]


async def test_an_earlier_period_in_nearly_the_same_words_does_not_close_the_current_date(
        db_session: AsyncSession, llm: dict[str, Any], prompts: list[Any]):
    """'had been sober since January 2023' beside 'has been sober since March 2024' is inside
    RESTATE_MAX_DISTANCE and marked corrected; the peer's words do not name the current value, so
    the current sober date stays open. Here the pair is 0.045 apart (unit(0) vs unit(0, 0.3))."""
    old, new, old_closer, new_closer = await _judged_pair(
        db_session, llm, prompts, old_text="user has been sober for two years", old_dated=True,
        old_said_after=False, new_text="user had been sober since three years ago, before the slip", reason="corrected",
        new_vec=unit(0), words="I had been sober since three years ago, before the slip last summer")
    assert old_closer is None and new_closer == old


async def test_stopwords_in_the_peers_words_do_not_name_the_old_value(db_session: AsyncSession):
    """'has' and 'for' are in the old fact and not the new one, and in the peer's words: they are
    stopwords, so they do not name the old value. The value words do."""
    old_s, new_s = "Noor has been sober since March 2024", "Noor had been sober since January 2023"
    said_s = "I had been sober since January 2023 before I relapsed. My sponsor has been great."
    old_f, new_f = "user has been sober for two years", "user had a drink three years ago"
    said_f = "I had a drink three years ago, it has been hard for me"
    fixed = "sorry, it was three years ago I moved to Leeds, not two"
    old_l, new_l = "user moved to Leeds two years ago", "user actually moved to Leeds three years ago"
    named = "no, since March 2024, not January"
    lex = await T.word_lexemes(db_session, (w for t in (old_s, new_s, said_s, old_f, new_f, said_f, fixed, old_l, new_l, named)
                                            for w in T.words_of(t)))
    assert lex["has"] == "" and lex["for"] == ""
    assert not T.names_old_value(said_s, new_s, old_s, lex)
    assert not T.names_old_value(said_f, new_f, old_f, lex)
    assert T.names_old_value(fixed, new_l, old_l, lex)
    assert T.names_old_value(named, new_s, old_s, lex)
    assert "has" not in T.old_value_words(new_s, [old_s], lex)
    assert T.old_value_words(new_s, [old_s], lex) == ["march", "2024"]


async def test_has_and_for_in_the_peers_words_do_not_let_a_mark_close_the_current_date(
        db_session: AsyncSession, llm: dict[str, Any], prompts: list[Any]):
    """The earlier-period pair inside RESTATE_MAX_DISTANCE, marked corrected, and the peer's words
    share only 'has' and 'for' with the old fact beyond the new one's words: the current date stays open."""
    old, new, old_closer, new_closer = await _judged_pair(
        db_session, llm, prompts, old_text="user has been sober for two years", old_dated=True,
        old_said_after=False, new_text="user had been sober since three years ago, before the slip", reason="corrected",
        new_vec=unit(0), words="I had been sober since three years ago, before the slip. It has been hard for me.")
    assert old_closer is None and new_closer == old


def test_a_fact_anchored_to_its_own_said_day_is_not_dated():
    import datetime as dt

    said = dt.datetime(2026, 3, 10, 15, 30, tzinfo=dt.UTC)
    new = T.Pending("n", "user lives in York", said + dt.timedelta(days=5), said + dt.timedelta(days=5), None)
    assert not T.correction_shape(new, T.Old("o", "user lives in Leeds", said, dt.datetime(2026, 3, 10, tzinfo=dt.UTC)))
    assert T.correction_shape(new, T.Old("o", "user lives in Leeds", said, dt.datetime(2026, 3, 9, tzinfo=dt.UTC)))
