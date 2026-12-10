"""verify.earlier_messages on a real database: the rows it returns are still readable after its
session closes. On the lab VM the ORM rows had expired and every L1/L2 batch raised
DetachedInstanceError, so the deriver ran without the member's earlier messages."""

from nanoid import generate as generate_nanoid
from sqlalchemy.ext.asyncio import AsyncSession

from src import models
from src.deriver import verify as v
from src.models import Peer, Workspace


async def test_earlier_messages_are_readable_after_the_session_closes(
    db_session: AsyncSession, sample_data: tuple[Workspace, Peer]
) -> None:
    workspace, peer = sample_data
    session = models.Session(name=str(generate_nanoid()), workspace_name=workspace.name)
    db_session.add(session)
    await db_session.flush()
    texts = ["I moved in with my sister Dana.", "She has two kids.", "Work starts at nine.", "Nights are hard."]
    messages = [
        models.Message(session_name=session.name, workspace_name=workspace.name, peer_name=peer.name,
                       content=t, seq_in_session=i + 1)
        for i, t in enumerate(texts)
    ]
    db_session.add_all(messages)
    await db_session.flush()
    ids = [m.id for m in messages]
    session_name, workspace_name = session.name, workspace.name
    await db_session.commit()

    got = await v.earlier_messages(workspace_name, session_name, ids[3], n=2)

    assert [m.content for m in got] == texts[1:3]
    assert [m.id for m in got] == ids[1:3]
    assert all(m.peer_name == peer.name and m.created_at is not None for m in got)
