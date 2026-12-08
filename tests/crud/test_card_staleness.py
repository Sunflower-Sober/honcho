# ruff: noqa: F401, F811 - pytest fixtures imported by name
"""The peer card after supersede closes a fact it states, and after an omni dream that wrote
no card. Each test fails without the change: nothing looked at the card when a fact closed,
and an omni dream whose deduction wrote no card left the peer with none. Synthetic text only."""

import datetime as dt
import importlib
from typing import Any

import pytest
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from src import models
from src.crud import card_staleness as CS
from src.crud import temporal_facts as T
from src.crud.peer_card import construct_peer_card_label
from src.dreamer import orchestrator as O
from src.dreamer.specialists import CardRefreshSpecialist
from src.schemas.configuration import DreamType
from src.utils.queue_payload import DreamPayload, create_dream_payload
from tests.crud.test_temporal_lease import (
    add_fact,
    closed_by,
    llm,
    make_collection,
    no_attempt_pauses,
    prompts,
    set_said,
    unit,
)

NOW = dt.datetime.now(dt.UTC)
# src.deriver exports a function named enqueue, so the module is reached by its path.
enqueue_mod = importlib.import_module("src.deriver.enqueue")
CARD = ["IDENTITY: Name: Dana", "ATTRIBUTE: Employer: Tansyfold Bakery"]


@pytest.fixture
def queued(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Dreams queued, instead of queueing them."""
    seen: list[dict[str, Any]] = []

    async def fake(workspace_name: str, **kw: Any) -> None:
        seen.append({"workspace": workspace_name, **kw})

    monkeypatch.setattr(enqueue_mod, "enqueue_dream", fake)
    return seen


async def set_card(db: AsyncSession, ws: str, card: list[str] | None) -> None:
    label = construct_peer_card_label(observer="u", observed="u")
    await db.execute(
        update(models.Peer)
        .where(models.Peer.workspace_name == ws, models.Peer.name == "u")
        .values(internal_metadata={label: card} if card else {})
    )
    await db.commit()


async def stale_pairs(db: AsyncSession, ws: str) -> list[list[str]]:
    meta = await db.scalar(
        select(models.Collection.internal_metadata).where(
            models.Collection.workspace_name == ws
        )
    )
    await db.commit()
    return (meta or {}).get(CS.CARD_STALE_KEY) or []


def close_first(prompts: list[Any]):
    def judge():
        _, olds = prompts[-1]
        return T.SupersedeOutput(closes=[T.SupersedeChoice(new=1, old=[1])])

    return judge


async def job_change(db: AsyncSession, ws: str, old_text: str) -> tuple[str, str]:
    old = await add_fact(db, ws, old_text, unit(0), processed=True)
    await set_said(db, old, NOW - dt.timedelta(days=30), processed=True)
    new = await add_fact(
        db, ws, "u quit and now works at the library", unit(0, 0.1), processed=False
    )
    await set_said(db, new, NOW, processed=False)
    return old, new


async def test_closing_a_fact_the_card_states_marks_the_card_and_queues_a_refresh(
    db_session: AsyncSession,
    llm: dict[str, Any],
    prompts: list[Any],
    queued: list[dict[str, Any]],
):
    ws, o, u = await make_collection(db_session)
    await set_card(db_session, ws, CARD)
    old, new = await job_change(db_session, ws, "u works at Tansyfold Bakery")
    llm["behaviour"] = close_first(prompts)
    await T.apply_temporal_backlog(ws, observer=o, observed=u)
    assert await closed_by(db_session, old) == new
    assert await stale_pairs(db_session, ws) == [[old, new]]
    assert [(q["dream_type"], q["trigger_reason"]) for q in queued] == [
        (DreamType.CARD_REFRESH, "card_fact_closed")
    ]

    # The refresh is shown the ended fact and what replaced it, then clears what it was shown.
    shown, ended = await CS.load_ended(ws, o, u)
    assert ended == [
        ("u works at Tansyfold Bakery", "u quit and now works at the library")
    ]
    prompt = CardRefreshSpecialist(ended=ended).build_user_prompt("u", None, CARD)
    assert (
        "ENDED: u works at Tansyfold Bakery" in prompt
        and "REPLACED BY: u quit and now works at the library" in prompt
    )
    later = [["x" * 21, "y" * 21]]
    await set_meta_pairs(db_session, ws, shown + later)
    await CS.clear_ended(ws, o, u, shown)
    assert await stale_pairs(db_session, ws) == later


async def set_meta_pairs(db: AsyncSession, ws: str, pairs: list[list[str]]) -> None:
    await db.execute(
        update(models.Collection)
        .where(models.Collection.workspace_name == ws)
        .values(internal_metadata={CS.CARD_STALE_KEY: pairs})
    )
    await db.commit()


@pytest.mark.parametrize(
    ("card", "old_text"),
    [
        (CARD, "u likes the cafe near the station"),  # the card does not state it
        (
            None,
            "u works at Tansyfold Bakery",
        ),  # no card yet: the first dream writes one
    ],
)
async def test_a_close_the_card_does_not_state_queues_nothing(
    db_session: AsyncSession,
    llm: dict[str, Any],
    prompts: list[Any],
    queued: list[dict[str, Any]],
    card: list[str] | None,
    old_text: str,
):
    ws, o, u = await make_collection(db_session)
    await set_card(db_session, ws, card)
    old, new = await job_change(db_session, ws, old_text)
    llm["behaviour"] = close_first(prompts)
    await T.apply_temporal_backlog(ws, observer=o, observed=u)
    assert await closed_by(db_session, old) == new
    assert await stale_pairs(db_session, ws) == []
    assert queued == []


def test_card_entries_stating():
    assert CS.card_entries_stating("u works at Tansyfold Bakery", CARD, "u") == [
        CARD[1]
    ]
    assert CS.card_entries_stating("u likes tea", CARD, "u") == []
    assert CS.card_entries_stating("u's name is Dana", CARD, "u") == [CARD[0]]


@pytest.mark.parametrize(("card", "rebuild_queued"), [(None, True), (CARD, False)])
async def test_an_omni_dream_that_leaves_no_card_queues_a_card_rebuild(
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
    queued: list[dict[str, Any]],
    card: list[str] | None,
    rebuild_queued: bool,
):
    ws, o, u = await make_collection(db_session)
    await set_card(db_session, ws, card)

    async def dream_without_card(**kw: Any) -> O.DreamResult:
        return O.DreamResult(
            run_id="r1",
            specialists_run=["deduction", "induction"],
            deduction_success=True,
            induction_success=True,
            surprisal_enabled=False,
            surprisal_conclusion_count=0,
            total_iterations=12,
            total_duration_ms=1.0,
            input_tokens=0,
            output_tokens=0,
        )

    monkeypatch.setattr(O, "run_dream", dream_without_card)
    payload = create_dream_payload(DreamType.OMNI, observer=o, observed=u)
    await O.process_dream(DreamPayload.model_validate(payload), ws)
    want = (
        [(DreamType.CARD_REFRESH, True, "omni_left_no_card")] if rebuild_queued else []
    )
    assert [
        (q["dream_type"], q["rebuild"], q["trigger_reason"]) for q in queued
    ] == want
