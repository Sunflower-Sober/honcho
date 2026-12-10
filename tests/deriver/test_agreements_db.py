# ruff: noqa: F811 - pytest fixtures imported by name
"""sam-agreements on a real database: the pending verify pass checks agreements in their own mode,
and supersede judges an agreement only against agreements."""

from typing import Any

import pytest
from nanoid import generate as generate_nanoid
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from src import crud, models, schemas
from src.config import settings
from src.crud import temporal_facts as tf
from src.deriver import verify as v
from src.models import Peer, Workspace
from tests.crud.test_temporal_lease import (  # noqa: F401 - pytest fixtures imported by name
    add_fact,
    closed_by,
    llm,
    make_collection,
    no_attempt_pauses,
    prompts,
    unit,
)


async def _seed(db_session: AsyncSession, workspace: Workspace, peer: Peer) -> tuple[str, list[str]]:
    sam = models.Peer(name=str(generate_nanoid()), workspace_name=workspace.name)
    session = models.Session(name=str(generate_nanoid()), workspace_name=workspace.name)
    db_session.add_all([sam, session])
    await db_session.flush()
    texts = [
        (sam.name, "Want me to check in with you Friday morning before the interview?"),
        (peer.name, "Yes please. And I'm nervous about the interview."),
        (sam.name, "Would you try box breathing when cravings hit?"),
        (peer.name, "No, breathing stuff never works for me."),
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


def _doc(session: str, content: str, cites: list[str], kind: str | None, verify: str | None = "pending",
         embedding: list[float] | None = None) -> schemas.DocumentCreate:
    return schemas.DocumentCreate(
        content=content, session_name=session, level="explicit",
        metadata=schemas.DocumentMetadata(message_ids=[1], message_created_at="2026-01-01T00:00:00Z",
                                          verify=verify, fact_kind=kind,
                                          agreement_type="promise" if kind else None),
        embedding=embedding or [0.1] * 1536, source_message_ids=cites,
    )


class _Names:
    def __init__(self, name: str) -> None:
        self.name = name


async def test_pending_agreements_get_the_agreement_mode(
    db_session: AsyncSession, sample_data: tuple[Workspace, Peer], monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace, peer = sample_data
    session, ids = await _seed(db_session, workspace, peer)
    workspace, peer = _Names(workspace.name), _Names(peer.name)
    res = await crud.create_documents(db_session, [
        _doc(session, f"The coach promised to check in with {peer.name} on Friday morning, and {peer.name} agreed.",
             [ids[0], ids[1]], "agreement"),
        _doc(session, f"{peer.name} and the coach agreed {peer.name} will use box breathing.", [ids[2], ids[3]],
             "agreement"),
        _doc(session, f"{peer.name} is nervous about an interview.", [ids[1]], None),
    ], workspace.name, observer=peer.name, observed=peer.name)
    await db_session.commit()
    await res.post_commit()

    prompts: list[str] = []

    class Resp:
        def __init__(self, content: Any) -> None:
            self.content, self.input_tokens, self.output_tokens = content, 10, 5

    async def call(**kw: Any) -> Resp:
        prompts.append(kw["prompt"])
        if "states an agreement between" in kw["prompt"]:
            n = next(i for i, line in enumerate(kw["prompt"].split("<note ")[1:]) if "box breathing" in line)
            return Resp(v.VerifyOutput(fixes=[v.Fix(note=n, action="drop", kind="not_agreed", text="")]))
        return Resp(v.VerifyOutput(fixes=[]))

    monkeypatch.setattr(v, "honcho_llm_call", call)
    stats = await v.verify_pending(workspace.name, peer.name, peer.name)
    assert stats is not None and (stats.facts, stats.kept, stats.dropped) == (3, 2, 1)
    assert len(prompts) == 2
    agreement_prompt = next(p for p in prompts if "states an agreement between" in p)
    assert "check in with you Friday morning" in agreement_prompt  # the coach's cited words are shown
    db_session.expire_all()
    live = (await db_session.execute(
        select(models.Document.content, models.Document.internal_metadata).where(
            models.Document.workspace_name == workspace.name, models.Document.deleted_at.is_(None))
    )).all()
    kinds = {c: (m or {}).get("fact_kind") for c, m in live}
    assert sorted(kinds.values(), key=str) == [None, "agreement"]
    assert not any("box breathing" in c for c in kinds)


async def test_supersede_keeps_agreements_and_facts_apart(
    db_session: AsyncSession, llm: dict[str, Any], prompts: list[Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings.DERIVER, "AGREEMENTS_ENABLED", True)
    ws, o, u = await make_collection(db_session)
    old_ag = await add_fact(db_session, ws, "The coach checks in with u every Monday.", unit(0), processed=True)
    gym = await add_fact(db_session, ws, "u goes to the gym every Monday.", unit(0, 0.05), processed=True)
    new_ag = await add_fact(db_session, ws, "u asked the coach to move the check-in to Tuesday.", unit(0, 0.1),
                            processed=False)
    for row in (old_ag, new_ag):
        await db_session.execute(update(models.Document).where(
            models.Document.tenant_id == models.scoped_tenant_id(), models.Document.id == row).values(
            internal_metadata=models.Document.internal_metadata.op("||")({"fact_kind": "agreement"})))
    await db_session.commit()

    def close_all():
        judged, olds = prompts[-1]
        return tf.SupersedeOutput(closes=[tf.SupersedeChoice(new=1, old=list(range(1, len(olds) + 1)))])

    llm["behaviour"] = close_all
    token = await tf.take_lease(ws, o, u)
    assert token
    try:
        await tf.apply_temporal(ws, observer=o, observed=u, lease=token)
    finally:
        await tf.release_lease(ws, o, u, token)
    judged, olds = prompts[-1]
    assert [x.id for x in olds] == [old_ag] and judged[0].agreement and olds[0].agreement
    assert await closed_by(db_session, old_ag) == new_ag
    assert await closed_by(db_session, gym) is None


async def test_a_cross_kind_close_from_the_judge_is_refused(
    db_session: AsyncSession, llm: dict[str, Any], prompts: list[Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the switch off the kind filter still runs when a pending row is an agreement, so a
    judge that would close everything never sees the member's fact."""
    ws, o, u = await make_collection(db_session)
    gym = await add_fact(db_session, ws, "u goes to the gym every Monday.", unit(0), processed=True)
    new_ag = await add_fact(db_session, ws, "u asked the coach to check in every Monday.", unit(0, 0.05),
                            processed=False)
    await db_session.execute(update(models.Document).where(
        models.Document.tenant_id == models.scoped_tenant_id(), models.Document.id == new_ag).values(
        internal_metadata=models.Document.internal_metadata.op("||")({"fact_kind": "agreement"})))
    await db_session.commit()
    llm["behaviour"] = lambda: tf.SupersedeOutput(closes=[tf.SupersedeChoice(new=1, old=[1])])
    token = await tf.take_lease(ws, o, u)
    assert token
    try:
        await tf.apply_temporal(ws, observer=o, observed=u, lease=token)
    finally:
        await tf.release_lease(ws, o, u, token)
    assert await closed_by(db_session, gym) is None
