"""On a real database: the pending pass, the verify fields on saved facts, and the recall's source
spans (src/deriver/verify.py, src/crud/hybrid_context.py)."""

import re
from typing import Any

import pytest
from nanoid import generate as generate_nanoid
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from src import crud, models, schemas
from src.config import settings
from src.crud import hybrid_context as hc
from src.deriver import verify as v
from src.models import Peer, Workspace


async def _seed(db_session: AsyncSession, workspace: Workspace, peer: Peer) -> tuple[str, list[str]]:
    sam = models.Peer(name=str(generate_nanoid()), workspace_name=workspace.name)
    session = models.Session(name=str(generate_nanoid()), workspace_name=workspace.name)
    db_session.add_all([sam, session])
    await db_session.flush()
    texts = [
        (sam.name, "Is your wife coming to the party?"),
        (peer.name, "my partner Robin asked me to come to her work party"),
        (peer.name, "I had one beer last night"),
    ]
    messages = [
        models.Message(session_name=session.name, workspace_name=workspace.name, peer_name=p,
                       content=t, seq_in_session=i + 1)
        for i, (p, t) in enumerate(texts)
    ]
    db_session.add_all(messages)
    db_session.add(models.Collection(workspace_name=workspace.name, observer=peer.name, observed=peer.name))
    await db_session.flush()
    ids = [m.public_id for m in messages]
    await db_session.commit()
    return session.name, ids


def _doc(session: str, content: str, cites: list[str], verify: str | None) -> schemas.DocumentCreate:
    return schemas.DocumentCreate(
        content=content, session_name=session, level="explicit",
        metadata=schemas.DocumentMetadata(message_ids=[1], message_created_at="2026-01-01T00:00:00Z",
                                          verify=verify),
        embedding=[0.1] * 1536, source_message_ids=cites,
    )


class _Names:
    def __init__(self, name: str) -> None:
        self.name = name


@pytest.fixture
def fake_verify(monkeypatch: pytest.MonkeyPatch):
    def install(fixes: list[dict[str, Any]] | Exception) -> list[str]:
        prompts: list[str] = []

        class Resp:
            def __init__(self, content: Any) -> None:
                self.content = content
                self.input_tokens = 10
                self.output_tokens = 5

        async def call(**kw: Any) -> Resp:
            prompts.append(kw["prompt"])
            if isinstance(fixes, Exception):
                raise fixes
            # Fixes name a note by its text ("match"): the pending pass reads in id order.
            notes = {t: int(n) for n, t in re.findall(r'<note n="(\d+)"[^>]*>([^<]*)', kw["prompt"])}
            out = []
            for f in fixes:
                f = dict(f)
                if "match" in f:
                    m = f.pop("match")
                    f["note"] = next(n for t, n in notes.items() if m in t)
                out.append(v.Fix(**f))
            return Resp(v.VerifyOutput(fixes=out))

        monkeypatch.setattr(v, "honcho_llm_call", call)
        return prompts

    return install


async def _live(db_session: AsyncSession, workspace: str) -> dict[str, dict[str, Any]]:
    rows = (await db_session.execute(
        select(models.Document.content, models.Document.internal_metadata).where(
            models.Document.workspace_name == workspace, models.Document.deleted_at.is_(None))
    )).all()
    return {c: m for c, m in rows}


async def test_pending_facts_are_checked_later(
    db_session: AsyncSession, sample_data: tuple[Workspace, Peer], fake_verify: Any
) -> None:
    workspace, peer = sample_data
    session, ids = await _seed(db_session, workspace, peer)
    workspace, peer = _Names(workspace.name), _Names(peer.name)  # plain names: expire_all below
    res = await crud.create_documents(db_session, [
        _doc(session, f"{peer.name}'s wife Robin invited {peer.name} to her work party.", [ids[1]], "pending"),
        _doc(session, f"{peer.name} drinks beer every night.", [ids[2]], "pending"),
        _doc(session, f"{peer.name} had one beer last night.", [ids[2]], "pending"),
        _doc(session, f"{peer.name} likes tea.", [ids[2]], "kept"),
    ], workspace.name, observer=peer.name, observed=peer.name)
    await db_session.commit()
    await res.post_commit()

    prompts = fake_verify([
        {"match": "wife Robin", "action": "repair", "kind": "own_word",
         "text": f"{peer.name}'s partner Robin invited {peer.name} to her work party."},
        {"match": "every night", "action": "drop", "kind": "habit_from_once", "text": ""},
    ])
    stats = await v.verify_pending(workspace.name, peer.name, peer.name)
    assert stats is not None
    assert (stats.facts, stats.kept, stats.repaired, stats.dropped, stats.pending) == (3, 1, 1, 1, 0)
    # The checker saw the cited messages and Sam's question before them, by author.
    assert 'from="other"' in prompts[0] and "Is your wife coming" in prompts[0]

    db_session.expire_all()
    live = await _live(db_session, workspace.name)
    assert set(live) == {
        f"{peer.name}'s partner Robin invited {peer.name} to her work party.",
        f"{peer.name} had one beer last night.",
        f"{peer.name} likes tea.",
    }
    repaired = live[f"{peer.name}'s partner Robin invited {peer.name} to her work party."]
    assert repaired["verify"] == "repaired" and repaired["verify_kind"] == "own_word"
    assert repaired["verified_from"].startswith(f"{peer.name}'s wife")
    assert live[f"{peer.name} had one beer last night."]["verify"] == "kept"
    # The repaired fact keeps its citation.
    new_id = (await db_session.execute(select(models.Document.id).where(
        models.Document.workspace_name == workspace.name,
        models.Document.content.like("%partner Robin%")))).scalar_one()
    cites = (await db_session.execute(select(models.ConclusionSourceMessage.message_id).where(
        models.ConclusionSourceMessage.conclusion_id == new_id))).scalars().all()
    assert list(cites) == [ids[1]]

    # Nothing pending: the next pass makes no call.
    prompts.clear()
    assert await v.verify_pending(workspace.name, peer.name, peer.name) is None
    assert prompts == []


async def test_a_failed_call_leaves_them_pending(
    db_session: AsyncSession, sample_data: tuple[Workspace, Peer], fake_verify: Any
) -> None:
    workspace, peer = sample_data
    session, ids = await _seed(db_session, workspace, peer)
    workspace, peer = _Names(workspace.name), _Names(peer.name)
    res = await crud.create_documents(db_session, [_doc(session, f"{peer.name} had a beer.", [ids[2]], "pending")],
                                      workspace.name, observer=peer.name, observed=peer.name)
    await db_session.commit()
    await res.post_commit()
    fake_verify(RuntimeError("down"))
    stats = await v.verify_pending(workspace.name, peer.name, peer.name)
    assert stats is not None and stats.pending == 1
    db_session.expire_all()
    assert (await _live(db_session, workspace.name))[f"{peer.name} had a beer."]["verify"] == "pending"


async def test_recall_attaches_the_members_words(
    db_session: AsyncSession, sample_data: tuple[Workspace, Peer], monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace, peer = sample_data
    session, ids = await _seed(db_session, workspace, peer)
    res = await crud.create_documents(db_session, [
        _doc(session, f"{peer.name}'s wife invited {peer.name} to her work party.", [ids[0], ids[1]], None),
    ], workspace.name, observer=peer.name, observed=peer.name)
    await db_session.commit()
    await res.post_commit()
    fid = (await db_session.execute(select(models.Document.id).where(
        models.Document.workspace_name == workspace.name))).scalar_one()
    import datetime as dt

    item = hc.Item("fact", fid, f"{peer.name}'s wife invited {peer.name} to her work party.",
                   dt.datetime.now(dt.UTC), 1.0)
    await hc._attach_sources(db_session, workspace.name, peer.name, {fid: item})  # pyright: ignore[reportPrivateUsage]
    # The member's message, not Sam's question that the fact also cites.
    assert item.source_id == ids[1]
    assert item.source_span == "my partner Robin asked me to come to her work party"
    assert settings.TEMPORAL.RECALL_SOURCE is False  # off by default


async def test_recall_levels_switch(
    db_session: AsyncSession, sample_data: tuple[Workspace, Peer], monkeypatch: pytest.MonkeyPatch
) -> None:
    import datetime as dt

    workspace, peer = sample_data
    session, ids = await _seed(db_session, workspace, peer)
    w, p = workspace.name, peer.name
    explicit = _doc(session, f"{p} had one beer last night.", [ids[2]], None)
    res = await crud.create_documents(db_session, [explicit], w, observer=p, observed=p)
    await db_session.commit()
    await res.post_commit()
    premise = (await db_session.execute(select(models.Document.id).where(
        models.Document.workspace_name == w))).scalar_one()
    deductive = schemas.DocumentCreate(
        content=f"{p} drinks when stressed.", session_name=session, level="deductive",
        metadata=schemas.DocumentMetadata(message_ids=[1], message_created_at="2026-01-01T00:00:00Z"),
        embedding=[0.1] * 1536, source_ids=[premise],
    )
    res = await crud.create_documents(db_session, [deductive], w, observer=p, observed=p)
    await db_session.commit()
    await res.post_commit()
    ref = dt.datetime.now(dt.UTC) + dt.timedelta(days=1)

    async def candidates() -> set[str]:
        scores = await hc._fact_candidates(db_session, w, p, p, "beer", None, ref, [], {})  # pyright: ignore[reportPrivateUsage]
        rows = (await db_session.execute(select(models.Document.level).where(
            models.Document.id.in_(list(scores))))).scalars().all()
        return set(rows)

    assert await candidates() == {"explicit"}  # default: explicit only
    monkeypatch.setattr(settings.TEMPORAL, "RECALL_LEVELS", [])
    assert await candidates() == {"explicit", "deductive"}  # empty: every level


async def test_grouped_check_is_due_by_count_or_age(
    db_session: AsyncSession, sample_data: tuple[Workspace, Peer], monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace, peer = sample_data
    session, ids = await _seed(db_session, workspace, peer)
    w, p = workspace.name, peer.name
    monkeypatch.setattr(settings.DERIVER, "VERIFY_GROUP_MIN", 3)
    monkeypatch.setattr(settings.DERIVER, "VERIFY_GROUP_MAX_AGE_SECONDS", 3600)
    assert await v.verify_due(w, p, p) is False  # nothing waiting
    res = await crud.create_documents(db_session, [
        _doc(session, f"{p} fact {i}.", [ids[2]], "pending") for i in range(2)
    ], w, observer=p, observed=p)
    await db_session.commit()
    await res.post_commit()
    assert await v.verify_due(w, p, p) is False
    monkeypatch.setattr(settings.DERIVER, "VERIFY_GROUP_MAX_AGE_SECONDS", 0)
    assert await v.verify_due(w, p, p) is True  # old enough
    monkeypatch.setattr(settings.DERIVER, "VERIFY_GROUP_MAX_AGE_SECONDS", 3600)
    res = await crud.create_documents(db_session, [_doc(session, f"{p} fact 9.", [ids[2]], "pending")],
                                      w, observer=p, observed=p)
    await db_session.commit()
    await res.post_commit()
    assert await v.verify_due(w, p, p) is True


async def test_a_claimed_fact_is_not_claimed_twice(
    db_session: AsyncSession, sample_data: tuple[Workspace, Peer], monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace, peer = sample_data
    session, ids = await _seed(db_session, workspace, peer)
    w, p = workspace.name, peer.name
    res = await crud.create_documents(db_session, [
        _doc(session, f"{p} fact {i}.", [ids[2]], "pending") for i in range(3)
    ], w, observer=p, observed=p)
    await db_session.commit()
    await res.post_commit()
    first = await v._claim(w, p, p, 2)  # pyright: ignore[reportPrivateUsage]
    second = await v._claim(w, p, p, 10)  # pyright: ignore[reportPrivateUsage]
    assert len(first) == 2 and len(second) == 1 and not set(first) & set(second)
    assert await v._claim(w, p, p, 10) == []  # pyright: ignore[reportPrivateUsage]
    # A claim older than the timeout (a crashed worker) is taken again.
    monkeypatch.setattr(v, "CLAIM_TIMEOUT_SECONDS", -1)
    assert len(await v._claim(w, p, p, 10)) == 3  # pyright: ignore[reportPrivateUsage]


async def test_the_sweep_checks_old_waiting_facts(
    db_session: AsyncSession, sample_data: tuple[Workspace, Peer], fake_verify: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace, peer = sample_data
    session, ids = await _seed(db_session, workspace, peer)
    w, p = workspace.name, peer.name
    res = await crud.create_documents(db_session, [_doc(session, f"{p} had one beer last night.", [ids[2]], "pending")],
                                      w, observer=p, observed=p)
    await db_session.commit()
    await res.post_commit()
    prompts = fake_verify([])
    monkeypatch.setattr(settings.DERIVER, "VERIFY_GROUP_MAX_AGE_SECONDS", 0)
    assert await v.sweep_verify() >= 1
    assert prompts  # one grouped call
    db_session.expire_all()
    assert (await _live(db_session, w))[f"{p} had one beer last night."]["verify"] == "kept"


async def test_the_deriver_drops_an_uncited_fact_before_saving(monkeypatch: pytest.MonkeyPatch) -> None:
    """With the verify pass on (the default), a fact that cites no member message is not saved."""
    import datetime as dt
    from unittest.mock import AsyncMock, Mock, patch

    from src.deriver.deriver import process_representation_tasks_batch
    from src.llm import HonchoLLMCallResponse
    from src.utils.representation import ExplicitObservationBase, PromptRepresentation

    assert settings.DERIVER.VERIFY_ENABLED is True
    message = Mock(id=1, public_id="msg_x", session_name="s", workspace_name="w", peer_name="alice",
                   content="hello", token_count=5, created_at=dt.datetime.now(dt.UTC))
    configuration = Mock()
    configuration.reasoning.enabled = True
    configuration.reasoning.custom_instructions = None
    configuration.reasoning.custom_instructions_source = None
    response = HonchoLLMCallResponse(
        content=PromptRepresentation(explicit=[ExplicitObservationBase(content="alice is a nurse")]),
        input_tokens=10, output_tokens=5, finish_reasons=["STOP"],
    )
    manager = Mock()
    manager.save_representation = AsyncMock()

    async def no_earlier(*_a: Any, **_k: Any) -> list[Any]:
        return []

    with (
        patch("src.deriver.deriver.honcho_llm_call", new_callable=AsyncMock, return_value=response),
        patch("src.deriver.deriver.RepresentationManager", return_value=manager),
        patch("src.deriver.deriver.earlier_messages", no_earlier),
    ):
        await process_representation_tasks_batch(
            messages=[message], message_level_configuration=configuration, observers=["alice"],
            observed="alice", queue_item_message_ids=[1], session_id="s1",
        )
    manager.save_representation.assert_not_called()
