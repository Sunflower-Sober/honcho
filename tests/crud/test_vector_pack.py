"""Member packs (src/crud/vector_pack.py): recall through a member's pack gives exactly what
recall through the source tables gives, and a delete is never served from a pack.

- equality on a synthetic member (vector, keyword, trigram and recency lists, the rendered text
  and the chosen items in order);
- every delete path: a fact soft- or hard-deleted, a message forgotten or hard-deleted, an
  embedding deleted, a session, peer or workspace tombstoned; also from a pack this process
  holds in its cache;
- a differential test: random writes, supersedes, citations, deletes and folds, comparing the
  two paths after each step.
"""

import datetime as dt
import os
import random

import numpy as np
import pytest
from nanoid import generate as generate_nanoid
from sqlalchemy import delete, func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from src import models
from src.config import settings
from src.crud import hybrid_context as hc
from src.crud import vector_pack as vp

DIM = settings.EMBEDDING.VECTOR_DIMENSIONS
_real_wait_for_xids = vp.wait_for_xids
WORDS = [
    "sponsor",
    "meeting",
    "craving",
    "relapse",
    "walking",
    "daughter",
    "sister",
    "brother",
    "work",
    "shift",
    "coffee",
    "morning",
    "evening",
    "sleep",
    "anxiety",
    "gym",
    "running",
    "cooking",
    "garden",
    "church",
    "therapist",
    "doctor",
    "medication",
    "birthday",
    "holiday",
    "weekend",
    "money",
    "rent",
    "landlord",
    "dog",
    "cat",
    "beach",
    "mountain",
    "bicycle",
    "guitar",
    "painting",
    "reading",
    "beer",
    "wine",
    "vodka",
    "whiskey",
    "cigarettes",
    "vaping",
    "smoking",
    "sober",
    "clean",
    "thirty",
    "days",
    "months",
    "anniversary",
]


class Member:
    def __init__(self, db: AsyncSession, seed: int) -> None:
        self.db = db
        self.rng = random.Random(seed)
        self.np = np.random.default_rng(seed)
        self.centers = self.np.normal(size=(6, DIM))
        self.ws = str(generate_nanoid())
        self.t = dt.datetime.now(dt.UTC) - dt.timedelta(days=60)
        self.facts: list[str] = []
        self.msgs: list[str] = []
        self.seq = 0

    def vec(self) -> list[float]:
        v = self.centers[self.rng.randrange(6)] + 0.7 * self.np.normal(size=DIM)
        return (v / np.linalg.norm(v)).tolist()

    def sentence(self, n: int = 8) -> str:
        return " ".join(self.rng.choice(WORDS) for _ in range(n))

    def tick(self) -> dt.datetime:
        self.t += dt.timedelta(minutes=self.rng.randint(1, 600))
        return self.t

    async def create(self) -> None:
        db = self.db
        db.add(models.Workspace(name=self.ws))
        await db.flush()
        db.add(models.Peer(name="u", workspace_name=self.ws))
        db.add(models.Peer(name="sam", workspace_name=self.ws))
        for s in ("chat", "chat2"):
            db.add(models.Session(name=s, workspace_name=self.ws))
        await db.flush()
        db.add(models.Collection(workspace_name=self.ws, observer="u", observed="u"))
        await db.flush()

    async def add_fact(self, recorded: bool = True, vector: bool = True) -> str:
        t = self.tick()
        d = models.Document(
            workspace_name=self.ws,
            observer="u",
            observed="u",
            session_name=self.rng.choice(["chat", "chat2"]),
            content="synthetic " + self.sentence(),
            level="explicit",
            embedding=self.vec() if vector else None,
            created_at=t,
            recorded_at=t if recorded else None,
            valid_from=t,
        )
        self.db.add(d)
        await self.db.flush()
        self.facts.append(d.id)
        return d.id

    async def add_message(self, author: str = "u", embed: bool = True) -> str:
        t = self.tick()
        self.seq += 1
        session = self.rng.choice(["chat", "chat2"])
        m = models.Message(
            workspace_name=self.ws,
            session_name=session,
            peer_name=author,
            content="synthetic " + self.sentence(12),
            seq_in_session=self.seq,
            created_at=t,
        )
        self.db.add(m)
        await self.db.flush()
        if embed:
            self.db.add(
                models.MessageEmbedding(
                    content=m.content,
                    embedding=self.vec(),
                    message_id=m.public_id,
                    workspace_name=self.ws,
                    session_name=session,
                    peer_name=author,
                    created_at=t,
                    sync_state="synced",
                )
            )
        if author == "u":
            self.msgs.append(m.public_id)
        return m.public_id

    async def build(self, n_facts: int = 120, n_msgs: int = 90) -> None:
        await self.create()
        for _ in range(n_facts):
            await self.add_fact()
        for _ in range(n_msgs):
            await self.add_message()
            if self.rng.random() < 0.5:
                await self.add_message(author="sam")
        await self.db.commit()

    def query(self) -> tuple[str, list[float]]:
        words = self.sentence(6).split()
        if self.rng.random() < 0.6:  # a typo: exercises the trigram list
            w = self.rng.choice([x for x in words if len(x) > 5] or ["sponsorr"])
            words.append(w[:-2] + w[-1] + w[-2])
        return " ".join(words), self.vec()


async def recall(
    m: Member,
    query: str,
    emb: list[float],
    pack_on: bool,
    monkeypatch: pytest.MonkeyPatch,
    ref: dt.datetime | None = None,
) -> tuple[str, list[tuple[str, str]]]:
    monkeypatch.setattr(settings.TEMPORAL, "VECTOR_PACK", pack_on)
    chosen: list[tuple[str, str]] = []
    real = hc.select_items

    def spy(*a: object, **k: object) -> list[hc.Item]:
        r = real(*a, **k)  # type: ignore[arg-type]
        chosen.extend((i.kind, i.id) for i in r)
        return r

    monkeypatch.setattr(hc, "select_items", spy)
    try:
        text_ = await hc.hybrid_peer_context(
            m.ws,
            observer="u",
            observed="u",
            query=query,
            embedding=emb,
            reference_time=ref or (m.t + dt.timedelta(hours=1)),
            max_tokens=1200,
            skip_recent_messages=3,
        )
    finally:
        monkeypatch.setattr(hc, "select_items", real)
    return text_, chosen


async def same(
    m: Member,
    monkeypatch: pytest.MonkeyPatch,
    n: int = 2,
    ref: dt.datetime | None = None,
) -> str:
    out = ""
    for _ in range(n):
        q, e = m.query()
        a = await recall(m, q, e, False, monkeypatch, ref)
        b = await recall(m, q, e, True, monkeypatch, ref)
        assert b == a
        out += a[0]
    return out


@pytest.fixture(autouse=True)
def _recall_all_levels(monkeypatch: pytest.MonkeyPatch) -> None:
    """The member pack carries no fact level: these tests compare it with recall that has no level filter."""
    monkeypatch.setattr(settings.TEMPORAL, "RECALL_LEVELS", [])


@pytest.fixture(autouse=True)
def _fresh_pack_state(monkeypatch: pytest.MonkeyPatch) -> None:
    """Recall never builds a pack; tests build and fold explicitly."""
    vp.cache_clear()
    vp._build_backoff.clear()  # pyright: ignore[reportPrivateUsage]

    # Other xdist workers' open transactions share the cluster: the key wait is tested on its own.
    async def no_wait(*_a: object) -> bool:
        return True

    monkeypatch.setattr(vp, "wait_for_xids", no_wait)


async def build_packs(m: Member) -> None:
    await vp.refresh(m.db, vp.FACT, m.ws, "u", "u", full=True)
    await vp.refresh(m.db, vp.MESSAGE, m.ws, "", "u", full=True)
    await m.db.commit()


def test_quantized_scores_are_within_their_bound():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(500, DIM))
    q16, scale, resid = vp.quantize(x)
    q = rng.normal(size=DIM)
    q /= np.linalg.norm(q)
    exact = (x / np.linalg.norm(x, axis=1, keepdims=True)) @ q
    approx = vp._scores(q16, scale, q)
    assert np.all(np.abs(exact - approx) <= resid + 1e-9)


@pytest.mark.asyncio
async def test_pack_recall_equals_source_recall(
    db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
):
    m = Member(db_session, 7)
    await m.build()
    await build_packs(m)
    before = dict(vp.counts)
    await same(m, monkeypatch, n=6)
    assert vp.counts["fact_pack"] == before["fact_pack"] + 6
    assert vp.counts["message_pack"] == before["message_pack"] + 6


@pytest.mark.asyncio
async def test_rows_written_after_the_pack_are_read(
    db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
):
    m = Member(db_session, 8)
    await m.build()
    await build_packs(m)
    for _ in range(5):
        await m.add_fact()
        await m.add_message()
    await m.add_fact(recorded=False, vector=False)
    await db_session.commit()
    await same(m, monkeypatch, n=4)


async def _forget(
    m: Member,
    monkeypatch: pytest.MonkeyPatch,
    change: object,
    gone: str,
    gone_text: str,
) -> None:
    """Recall once (fills the process cache), apply ``change``, and check that the pack path
    no longer shows ``gone`` and equals the source path."""
    await same(m, monkeypatch, n=1)
    await change()  # type: ignore[operator]
    await db_session_commit(m)
    for _ in range(3):
        q, e = m.query()
        a = await recall(m, q, e, False, monkeypatch)
        b = await recall(m, q, e, True, monkeypatch)
        assert b == a
        assert gone_text not in b[0]
        assert all(i != gone for _, i in b[1])


async def db_session_commit(m: Member) -> None:
    await m.db.commit()


async def _member_with_marked(db: AsyncSession, seed: int) -> tuple[Member, str, str]:
    m = Member(db, seed)
    await m.build()
    # One fact and one message that every query finds: an unusual word in the text and the
    # query's own direction (set per query below through the vector).
    f = await m.add_fact()
    msg = await m.add_message()
    await db.execute(
        update(models.Document)
        .where(models.Document.id == f)
        .values(content="synthetic zebrafish marker fact")
    )
    await db.execute(
        update(models.Message)
        .where(models.Message.public_id == msg)
        .values(content="synthetic zebrafish marker message")
    )
    await db.commit()
    await build_packs(m)
    real_query = m.query
    m.query = lambda: (real_query()[0] + " zebrafish", m.vec())  # type: ignore[method-assign]
    return m, f, msg


@pytest.mark.asyncio
async def test_soft_deleted_fact_is_gone(
    db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
):
    m, f, _ = await _member_with_marked(db_session, 11)

    async def change() -> None:
        await db_session.execute(
            update(models.Document)
            .where(models.Document.id == f)
            .values(deleted_at=func.now())
        )

    await _forget(m, monkeypatch, change, f, "zebrafish marker fact")


@pytest.mark.asyncio
async def test_hard_deleted_fact_is_gone(
    db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
):
    m, f, _ = await _member_with_marked(db_session, 12)

    async def change() -> None:
        await db_session.execute(delete(models.Document).where(models.Document.id == f))

    await _forget(m, monkeypatch, change, f, "zebrafish marker fact")


@pytest.mark.asyncio
async def test_forgotten_message_is_gone(
    db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
):
    m, _, msg = await _member_with_marked(db_session, 13)

    async def change() -> None:
        await db_session.execute(
            update(models.Message)
            .where(models.Message.public_id == msg)
            .values(deleted_at=func.now())
        )

    await _forget(m, monkeypatch, change, msg, "zebrafish marker message")


@pytest.mark.asyncio
async def test_hard_deleted_message_is_gone(
    db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
):
    m, _, msg = await _member_with_marked(db_session, 14)

    async def change() -> None:
        await db_session.execute(
            delete(models.MessageEmbedding).where(
                models.MessageEmbedding.message_id == msg
            )
        )
        await db_session.execute(
            delete(models.Message).where(models.Message.public_id == msg)
        )

    await _forget(m, monkeypatch, change, msg, "zebrafish marker message")


@pytest.mark.asyncio
async def test_deleted_embedding_leaves_the_vector_list(
    db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
):
    m = Member(db_session, 15)
    await m.build()
    await build_packs(m)
    await same(m, monkeypatch, n=1)
    await db_session.execute(
        delete(models.MessageEmbedding).where(
            models.MessageEmbedding.message_id.in_(m.msgs[:40])
        )
    )
    await db_session.commit()
    await same(m, monkeypatch, n=3)


@pytest.mark.parametrize("parent", ["session", "peer", "workspace"])
@pytest.mark.asyncio
async def test_tombstoned_parent_hides_its_rows(
    db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch, parent: str
):
    m, f, msg = await _member_with_marked(db_session, 16)
    await same(m, monkeypatch, n=1)
    if parent == "session":
        await db_session.execute(
            update(models.Session)
            .where(models.Session.workspace_name == m.ws)
            .values(deleted_at=func.now())
        )
    elif parent == "peer":
        await db_session.execute(
            update(models.Peer)
            .where(models.Peer.workspace_name == m.ws, models.Peer.name == "u")
            .values(deleted_at=func.now())
        )
    else:
        await db_session.execute(
            update(models.Workspace)
            .where(models.Workspace.name == m.ws)
            .values(deleted_at=func.now())
        )
    await db_session.commit()
    before = vp.counts["parent_change"]
    q, e = m.query()
    a = await recall(m, q, e, False, monkeypatch)
    b = await recall(m, q, e, True, monkeypatch)
    assert b == a
    assert "zebrafish" not in b[0]
    assert vp.counts["parent_change"] > before


@pytest.mark.asyncio
async def test_fold_writes_changes_into_the_pack(
    db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
):
    m = Member(db_session, 17)
    await m.build(n_facts=1100, n_msgs=20)  # three segments of facts
    await build_packs(m)
    for _ in range(4):
        await m.add_fact()
    await db_session.execute(
        update(models.Document)
        .where(models.Document.id == m.facts[3])
        .values(deleted_at=func.now())
    )
    await db_session.execute(
        update(models.Document)
        .where(models.Document.id == m.facts[700])
        .values(valid_to=m.t, superseded_by=m.facts[701])
    )
    await db_session.commit()
    await same(m, monkeypatch, n=2)
    await vp.refresh(db_session, vp.FACT, m.ws, "u", "u")
    await db_session.commit()
    pack = await vp.load(db_session, vp.FACT, m.ws, "u", "u")
    assert pack is not None
    assert m.facts[3] not in pack.index and m.facts[-1] in pack.index
    assert pack.rows[pack.index[m.facts[700]]].superseded_by == m.facts[701]
    left = await db_session.scalar(
        select(func.count())
        .select_from(models.VectorPackChange)
        .where(
            models.VectorPackChange.workspace_name == m.ws,
            models.VectorPackChange.kind == vp.FACT,
            models.VectorPackChange.xid < pack.wm_xid,
        )
    )
    assert left == 0
    await same(m, monkeypatch, n=2)


async def differential(
    db: AsyncSession, monkeypatch: pytest.MonkeyPatch, seed: int, steps: int
) -> int:
    """Random writes, supersedes, citations, deletes and folds; the two paths after each step."""
    m = Member(db, seed)
    await m.build(n_facts=80, n_msgs=60)
    await build_packs(m)
    D, M = models.Document, models.Message
    compared = 0
    cited: set[tuple[str, str]] = set()
    for _ in range(steps):
        op = m.rng.choice(
            [
                "fact",
                "fact",
                "pending",
                "message",
                "message",
                "supersede",
                "cite",
                "del_fact",
                "hard_fact",
                "del_msg",
                "record",
                "fold",
                "fold_msg",
                "rebuild",
            ]
        )
        live_f = [x for x in m.facts]
        if op == "fact":
            await m.add_fact()
        elif op == "pending":
            await m.add_fact(recorded=False)
        elif op == "message":
            await m.add_message(embed=m.rng.random() < 0.8)
        elif op == "supersede" and len(live_f) > 2:
            a, b = m.rng.sample(live_f, 2)
            await db.execute(
                update(D).where(D.id == a).values(valid_to=m.tick(), superseded_by=b)
            )
        elif op == "cite" and m.facts and m.msgs:
            pair = (m.rng.choice(m.facts), m.rng.choice(m.msgs))
            if pair not in cited:  # a pair is cited once (primary key)
                cited.add(pair)
                db.add(
                    models.ConclusionSourceMessage(
                        conclusion_id=pair[0], message_id=pair[1], workspace_name=m.ws
                    )
                )
        elif op == "del_fact" and live_f:
            await db.execute(
                update(D)
                .where(D.id == m.rng.choice(live_f))
                .values(deleted_at=func.now())
            )
        elif op == "hard_fact" and live_f:
            x = m.rng.choice(live_f)
            await db.execute(
                delete(models.ConclusionSourceMessage).where(
                    models.ConclusionSourceMessage.conclusion_id == x
                )
            )
            await db.execute(delete(D).where(D.id == x))
            m.facts.remove(x)
        elif op == "del_msg" and m.msgs:
            await db.execute(
                update(M)
                .where(M.public_id == m.rng.choice(m.msgs))
                .values(deleted_at=func.now())
            )
        elif op == "record":
            await db.execute(
                update(D)
                .where(D.workspace_name == m.ws, D.recorded_at.is_(None))
                .values(recorded_at=m.tick())
            )
        elif op == "fold":
            await vp.refresh(db, vp.FACT, m.ws, "u", "u")
        elif op == "fold_msg":
            await vp.refresh(db, vp.MESSAGE, m.ws, "", "u")
        elif op == "rebuild":
            await build_packs(m)
        await db.commit()
        ref = (
            None
            if m.rng.random() < 0.8
            else m.t - dt.timedelta(days=m.rng.randint(1, 40))
        )
        await same(m, monkeypatch, n=1, ref=ref)
        compared += 1
    return compared


@pytest.mark.asyncio
async def test_differential_pack_against_source(
    db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
):
    before = dict(vp.counts)
    assert await differential(db_session, monkeypatch, seed=101, steps=40) == 40
    # Both sides of every pack-path recall came from the pack (no fallback to the source).
    assert vp.counts["fact_pack"] - before["fact_pack"] == 40
    assert vp.counts["message_pack"] - before["message_pack"] == 40


@pytest.mark.asyncio
@pytest.mark.skipif(
    not os.environ.get("PACK_DIFF_SEEDS"),
    reason="long lab run: set PACK_DIFF_SEEDS and PACK_DIFF_STEPS",
)
async def test_differential_long(
    db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
):
    seeds, steps = (
        int(os.environ["PACK_DIFF_SEEDS"]),
        int(os.environ.get("PACK_DIFF_STEPS", "200")),
    )
    for seed in range(1000, 1000 + seeds):
        assert (
            await differential(db_session, monkeypatch, seed=seed, steps=steps) == steps
        )


@pytest.mark.asyncio
async def test_ts_rank_or_is_postgres_ts_rank(db_session: AsyncSession):
    """The in-memory ts_rank equals Postgres' float4 ts_rank bit for bit (the SQL path cuts
    its matches at KEYWORD_CAP by it), including lexemes repeated many times."""
    from sqlalchemy import text as sql_text

    from src.utils import keyword as kw

    rng = random.Random(7)
    vocab = ["aa", "bb", "cc", "dd", "ee"]
    for _ in range(300):
        doc = " ".join(
            rng.choice(vocab) for _ in range(rng.choice([1, 3, 10, 40, 300]))
        )
        q = rng.sample(vocab, rng.randint(1, 4))
        tsv, rank = (
            await db_session.execute(
                sql_text(
                    "select to_tsvector('simple', :d)::text, ts_rank(to_tsvector('simple', :d), to_tsquery('simple', :q))"
                ),
                {"d": doc, "q": " | ".join(q)},
            )
        ).one()
        # float4 arrives as its shortest decimal text: round it back to float4 to compare bits.
        assert hc._ts_rank_or(kw.parse_tsvector(tsv), q) == hc._f32(rank), (doc[:40], q)


@pytest.mark.asyncio
async def test_said_time_inputs_reach_the_pack(
    db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
):
    """A fact's said time comes from its metadata, the newest message it cites, or is unknown
    (said_time.py). Changing any of them after the pack was built gives the same recall on
    both paths: a pending fact citing a message, that message moved in time, a fact marked
    said-unknown, and a fact given a metadata message time."""
    from src.utils.said_time import SAID_UNKNOWN_KEY

    m = Member(db_session, 21)
    await m.build(n_facts=60, n_msgs=40)
    D, M = models.Document, models.Message
    pending = [await m.add_fact(recorded=False) for _ in range(6)]
    for f in pending[:3]:
        db_session.add(
            models.ConclusionSourceMessage(
                conclusion_id=f, message_id=m.rng.choice(m.msgs), workspace_name=m.ws
            )
        )
    await db_session.commit()
    await build_packs(m)
    await same(m, monkeypatch, n=2)
    cited = (
        await db_session.execute(
            select(models.ConclusionSourceMessage.message_id).where(
                models.ConclusionSourceMessage.conclusion_id == pending[0]
            )
        )
    ).scalar_one()
    await db_session.execute(
        update(M)
        .where(M.public_id == cited)
        .values(created_at=m.t + dt.timedelta(days=3))
    )
    await db_session.execute(
        update(D)
        .where(D.id == pending[3])
        .values(internal_metadata={SAID_UNKNOWN_KEY: True})
    )
    await db_session.execute(
        update(D)
        .where(D.id == pending[4])
        .values(internal_metadata={"message_created_at": "2026-01-02T03:04:05Z"})
    )
    await db_session.commit()
    await same(m, monkeypatch, n=3)


@pytest.mark.asyncio
async def test_members_without_a_pack_log_no_changes(db_session: AsyncSession):
    """With no pack key (the switch off, or a member never packed) the triggers write no log
    rows; once the member's pack is built, its writes are logged."""
    m = Member(db_session, 31)
    await m.build(n_facts=5, n_msgs=5)
    C = models.VectorPackChange
    logged = select(func.count()).select_from(C).where(C.workspace_name == m.ws)
    await m.add_fact()
    await m.add_message()
    await db_session.commit()
    assert await db_session.scalar(logged) == 0
    await build_packs(m)
    await m.add_fact()
    await m.add_message()
    await db_session.commit()
    assert await db_session.scalar(logged) >= 2


@pytest.mark.asyncio
async def test_key_wait_holds_for_a_transaction_that_wrote_before_the_key(db_engine):
    """ensure_key waits for a transaction that was running when the key was committed: a
    write whose trigger ran before the key existed must be in the pack's read."""
    import asyncio

    from sqlalchemy import text as sql_text
    from sqlalchemy.ext.asyncio import async_sessionmaker

    Session = async_sessionmaker(bind=db_engine, expire_on_commit=False)
    async with db_engine.connect() as raw, Session() as reader:
        writer = await raw.execution_options(isolation_level="READ COMMITTED")
        tx = await writer.begin()
        xid = str(await writer.scalar(sql_text("SELECT pg_current_xact_id()::text")))  # held, uncommitted
        running = [str(x) for x in await reader.scalar(sql_text(vp._RUNNING_AT_NOW))]
        assert xid in running
        waiter = asyncio.create_task(_real_wait_for_xids(reader, [xid]))
        await asyncio.sleep(0.3)
        assert not waiter.done()
        await tx.commit()
        assert await asyncio.wait_for(waiter, 5)


# ---------------------------------------------------------------- the deriver's builder


async def _active(m: Member, minutes_ago: int) -> None:
    """Set the member's collection's newest fact time (the builder's order)."""
    C = models.Collection
    await m.db.execute(
        update(C)
        .where(C.workspace_name == m.ws)
        .values(newest_explicit_at=dt.datetime.now(dt.UTC) - dt.timedelta(minutes=minutes_ago))
    )
    await m.db.commit()


async def _packed(m: Member) -> set[str]:
    P = models.VectorPack
    rows = await m.db.execute(select(P.kind).where(P.workspace_name == m.ws, P.seg == 0))
    return {r[0] for r in rows.all()}


@pytest.mark.asyncio
async def test_recall_without_a_pack_reads_sql_and_builds_nothing(
    db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
):
    m = Member(db_session, 40)
    await m.build(n_facts=30, n_msgs=20)
    before = dict(vp.counts)
    await same(m, monkeypatch, n=2)
    assert vp.counts["no_pack"] >= before["no_pack"] + 4
    assert vp.counts["fact_pack"] == before["fact_pack"]
    K = models.VectorPackKey
    assert await db_session.scalar(select(func.count()).select_from(K)) == 0
    assert await _packed(m) == set()


@pytest.mark.asyncio
async def test_builder_builds_the_most_recently_active_member_first(
    db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
):
    old, new = Member(db_session, 41), Member(db_session, 42)
    await old.build(n_facts=30, n_msgs=20)
    await new.build(n_facts=30, n_msgs=20)
    await _active(old, 600)
    await _active(new, 5)
    assert await vp.coverage() == {"members": 2, "missing": 2, "parent": 0, "stale": 0}
    t = await vp.targets()
    assert [(x.workspace_name, x.kind, x.reason) for x in t[:2]] == [
        (new.ws, vp.FACT, "missing"),
        (new.ws, vp.MESSAGE, "missing"),
    ]
    assert await vp.build_next() == 2
    assert await _packed(new) == {vp.FACT, vp.MESSAGE}
    assert await _packed(old) == set()
    assert await vp.build_next() == 2
    assert await _packed(old) == {vp.FACT, vp.MESSAGE}
    assert await vp.build_next() == 0
    assert await vp.coverage() == {"members": 2, "missing": 0, "parent": 0, "stale": 0}
    # Recall now reads the packs the builder wrote, with the same result as SQL.
    before = dict(vp.counts)
    await same(new, monkeypatch, n=2)
    assert vp.counts["fact_pack"] == before["fact_pack"] + 2
    assert vp.counts["message_pack"] == before["message_pack"] + 2


@pytest.mark.asyncio
async def test_builder_skips_members_without_live_facts(db_session: AsyncSession):
    gone, empty = Member(db_session, 43), Member(db_session, 44)
    await gone.build(n_facts=5, n_msgs=5)
    await empty.build(n_facts=0, n_msgs=5)
    await db_session.execute(
        update(models.Workspace).where(models.Workspace.name == gone.ws).values(deleted_at=func.now())
    )
    await db_session.commit()
    assert await vp.targets() == []
    assert await vp.build_next() == 0


@pytest.fixture
def _wm_after_commits(monkeypatch: pytest.MonkeyPatch) -> None:
    """The watermark is the cluster's snapshot xmin; other xdist workers' open transactions
    hold it below this test's commits. Here every write is committed before a pack is read,
    so the latest completed xid + 1 is a correct watermark."""
    from sqlalchemy import text as sql_text

    monkeypatch.setattr(vp, "_PG_XMIN", sql_text("SELECT pg_snapshot_xmax(pg_current_snapshot())::text::bigint"))


@pytest.mark.asyncio
@pytest.mark.usefixtures("_wm_after_commits")
async def test_builder_rebuilds_a_pack_after_a_session_change(
    db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
):
    m, _, _ = await _member_with_marked(db_session, 45)
    assert await vp.targets() == []
    await db_session.execute(
        update(models.Session)
        .where(models.Session.workspace_name == m.ws, models.Session.name == "chat2")
        .values(deleted_at=func.now())
    )
    await db_session.commit()
    before = vp.counts["parent_change"]
    await same(m, monkeypatch, n=1)
    assert vp.counts["parent_change"] > before  # recall reads SQL until the rebuild
    assert {(t.kind, t.reason) for t in await vp.targets()} == {
        (vp.FACT, "parent"),
        (vp.MESSAGE, "parent"),
    }
    assert await vp.build_next() == 2
    assert await vp.targets() == []
    assert await vp.build_next() == 0
    before = dict(vp.counts)
    await same(m, monkeypatch, n=2)
    assert vp.counts["parent_change"] == before["parent_change"]
    assert vp.counts["fact_pack"] == before["fact_pack"] + 2


@pytest.mark.asyncio
@pytest.mark.usefixtures("_wm_after_commits")
async def test_builder_folds_changes_no_pass_folded(
    db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
):
    m = Member(db_session, 46)
    await m.build(n_facts=30, n_msgs=20)
    await build_packs(m)
    await m.add_fact()
    await m.add_message()
    await db_session.commit()
    C = models.VectorPackChange
    logged = select(func.count()).select_from(C).where(C.workspace_name == m.ws)
    assert await db_session.scalar(logged) >= 2
    assert await vp.targets() == []  # younger than VECTOR_PACK_FOLD_AGE_S
    await db_session.execute(
        update(C).where(C.workspace_name == m.ws).values(changed_at=func.now() - dt.timedelta(hours=1))
    )
    await db_session.commit()
    assert {(t.kind, t.reason) for t in await vp.targets()} == {(vp.FACT, "fold"), (vp.MESSAGE, "fold")}
    assert await vp.build_next() == 2
    assert await db_session.scalar(logged) == 0
    assert await vp.targets() == []
    await same(m, monkeypatch, n=2)


@pytest.mark.asyncio
async def test_a_failed_build_waits_before_its_next_try(
    db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
):
    m = Member(db_session, 47)
    await m.build(n_facts=5, n_msgs=5)

    async def boom(*_a: object, **_k: object) -> int:
        raise RuntimeError("synthetic")

    monkeypatch.setattr(vp, "refresh", boom)
    assert await vp.build_next() == 1  # tried (not idle)
    assert await vp.build_next() == 0  # waiting: nothing else to build
    monkeypatch.undo()  # the real refresh again (undo also drops the fixture's no-wait)
    monkeypatch.setattr(vp, "wait_for_xids", _no_wait)
    vp._build_backoff.clear()  # pyright: ignore[reportPrivateUsage]  # the wait is over
    assert await vp.build_next() == 2
    assert await _packed(m) == {vp.FACT, vp.MESSAGE}


async def _no_wait(*_a: object) -> bool:
    return True


@pytest.mark.asyncio
async def test_drop_all_empties_the_pack_tables_and_stops_the_log(db_session: AsyncSession):
    m = Member(db_session, 48)
    await m.build(n_facts=10, n_msgs=10)
    await build_packs(m)
    assert await vp.drop_all() is True
    for table in (models.VectorPackKey, models.VectorPack, models.VectorPackChange):
        assert await db_session.scalar(select(func.count()).select_from(table)) == 0
    await m.add_fact()
    await m.add_message()
    await db_session.commit()
    C = models.VectorPackChange
    assert await db_session.scalar(select(func.count()).select_from(C)) == 0
    assert await vp.drop_all() is False


@pytest.mark.asyncio
@pytest.mark.parametrize("agreements,notes", [(0, False), (3, True)])
async def test_pack_recall_applies_the_level_rules_like_the_source(
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
    agreements: int,
    notes: bool,
):
    """With levels explicit+inductive (the production default), dream level L2, and optionally
    pinned agreements and dream notes, the pack path reads the same facts as the source path
    and still serves the recall."""
    m = Member(db_session, 21)
    await m.build()
    D = models.Document
    ids = list(m.facts)
    kinds = (
        [("deductive", None, None)] * 14
        + [("contradiction", None, None)] * 6
        + [("inductive", "occasions", None)] * 10
        + [("inductive", "trait", None)] * 10
        + [("explicit", None, "agreement")] * 6
    )
    for fid, (level, pattern, kind) in zip(ids, kinds, strict=False):
        d = (await db_session.execute(select(D).where(D.id == fid))).scalar_one()
        d.level = level
        meta = dict(d.internal_metadata or {})
        if pattern:
            meta["pattern_type"] = pattern
        if kind:
            meta["fact_kind"] = kind
        d.internal_metadata = meta
    # a closed fact whose successor is a dream conclusion of a level recall does not show
    old = (await db_session.execute(select(D).where(D.id == ids[60]))).scalar_one()
    old.superseded_by = ids[0]  # ids[0] is deductive
    old.valid_to = m.t
    await db_session.commit()
    await build_packs(m)
    monkeypatch.setattr(settings.TEMPORAL, "RECALL_LEVELS", ["explicit", "inductive"])
    monkeypatch.setattr(settings.DREAM, "INDUCTION_LEVEL", "L2")
    monkeypatch.setattr(settings.TEMPORAL, "RECALL_AGREEMENTS", agreements)
    monkeypatch.setattr(settings.TEMPORAL, "RECALL_DREAM_NOTES", notes)
    before = dict(vp.counts)
    await same(m, monkeypatch, n=6)
    assert vp.counts["fact_pack"] == before["fact_pack"] + 6
    # and the rules did something: a deductive fact is never chosen
    q, e = m.query()
    _, chosen = await recall(m, q, e, True, monkeypatch)
    assert not {i for k, i in chosen if k == "fact"} & set(ids[:20])
