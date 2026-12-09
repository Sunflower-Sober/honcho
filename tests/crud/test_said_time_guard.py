"""every date recall shows is the date the member said it.

Property, on Postgres: a random member with messages spread over two years is ingested in one bulk
call "today". Recall runs at each state production passes through: before any supersede run,
mid-backlog (one run of a few rows), settled, and after a dream. In every state, each rendered date
label is

- for a message, its own date;
- for a fact, the date of one of the messages it came from (its deriver batch), or
  "date unknown" when it has no real time;
- for a dream conclusion, the date of one of its premises' messages, or "date unknown";

never the ingest day (no source message is from that day here).

The no-query overview is read in every state too. Kept to synthetic text.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import os
import re
from dataclasses import dataclass, field

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from nanoid import generate as generate_nanoid
from sqlalchemy.ext.asyncio import AsyncSession

from src import models
from src.config import settings as app_settings
from src.crud import hybrid_context as hc
from src.crud import temporal_facts as T
from src.utils import agent_tools

EXAMPLES = int(os.environ.get("SAID_TIME_EXAMPLES", "25"))
UNKNOWN = "date unknown"
LINE = re.compile(r"^- \[([^\]]+)\] \"?.*?\b([FMD]\d+)\b")


@dataclass
class Member:
    ws: str
    msg_day: dict[str, str] = field(default_factory=dict)  # "M3" -> its date
    fact_days: dict[str, set[str]] = field(default_factory=dict)  # "F2" -> allowed labels
    fact_ids: dict[str, str] = field(default_factory=dict)  # "F2" -> document id


def _day(t: dt.datetime) -> str:
    return t.astimezone(dt.UTC).date().isoformat()


member_shape = st.fixed_dictionaries({
    # minutes before the ingest day's start of each message, over two years; sorted into
    # deriver batches. None is on the ingest day itself, so a label showing it is always wrong
    # and a run does not change with the clock.
    "ages": st.lists(st.integers(min_value=1, max_value=730 * 24 * 60), min_size=2, max_size=24),
    "batch": st.integers(min_value=1, max_value=6),
    # per batch: which of its messages each fact cites (empty: the model gave no source)
    "cites": st.lists(st.lists(st.integers(0, 5), max_size=3), min_size=1, max_size=24),
    # a fact with neither a source nor a message time (not written by today's deriver)
    "bare": st.booleans(),
    "mid_rows": st.integers(min_value=1, max_value=5),
    "dream_sources": st.lists(st.integers(0, 40), min_size=1, max_size=3),
})


async def _ingest(db: AsyncSession, shape: dict, now: dt.datetime) -> Member:
    """One bulk ingest: every message (its client time as created_at, as the app sends it),
    then the deriver's facts for each batch, all written now."""
    m = Member(ws=str(generate_nanoid()))
    db.add(models.Workspace(name=m.ws))
    await db.flush()
    db.add(models.Peer(name="u", workspace_name=m.ws))
    db.add(models.Session(name="chat", workspace_name=m.ws))
    await db.flush()
    db.add(models.Collection(workspace_name=m.ws, observer="u", observed="u"))
    midnight = now.replace(hour=0, minute=0, second=0, microsecond=0)
    times = sorted(midnight - dt.timedelta(minutes=a) for a in shape["ages"])
    msgs: list[models.Message] = []
    for i, t in enumerate(times):
        msg = models.Message(workspace_name=m.ws, session_name="chat", peer_name="u",
                             content=f"synthetic message M{i} about the garden", seq_in_session=i + 1,
                             created_at=t)
        db.add(msg)
        msgs.append(msg)
        m.msg_day[f"M{i}"] = _day(t)
    await db.flush()
    size = shape["batch"]
    batches = [msgs[i:i + size] for i in range(0, len(msgs), size)]
    n = 0
    for b, batch in enumerate(batches):
        cites = shape["cites"][b % len(shape["cites"])] or [None]
        for c in cites:
            key = f"F{n}"
            n += 1
            doc = models.Document(
                workspace_name=m.ws, observer="u", observed="u", session_name="chat", level="explicit",
                content=f"synthetic note {key} about the garden",
                internal_metadata={"message_ids": [], "message_created_at":
                                   batch[-1].created_at.astimezone(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")},
            )
            db.add(doc)
            await db.flush()
            if c is not None:
                cited = batch[c % len(batch)]
                db.add(models.ConclusionSourceMessage(conclusion_id=doc.id, message_id=cited.public_id,
                                                      workspace_name=m.ws))
            m.fact_ids[key] = doc.id
            m.fact_days[key] = {_day(x.created_at) for x in batch}
    if shape["bare"]:
        key = f"F{n}"
        doc = models.Document(workspace_name=m.ws, observer="u", observed="u", session_name="chat",
                              level="explicit", content=f"synthetic note {key} about the garden",
                              internal_metadata={})
        db.add(doc)
        await db.flush()
        m.fact_ids[key] = doc.id
        m.fact_days[key] = {UNKNOWN}
    await db.commit()
    return m


async def _dream(m: Member, picks: list[int]) -> None:
    """A dream conclusion from some of the facts, through the dreamer's own tool path."""
    keys = sorted(m.fact_ids)
    sources = sorted({keys[p % len(keys)] for p in picks})
    ctx = agent_tools.ToolContext(workspace_name=m.ws, observer="u", observed="u", session_name=None,
                                  current_messages=None, include_observation_ids=False, db_lock=asyncio.Lock())
    out = await agent_tools._handle_create_observations_impl(  # pyright: ignore[reportPrivateUsage]
        ctx, {"observations": [{"content": "synthetic note D0 about the garden", "level": "deductive",
                                "source_ids": [m.fact_ids[k] for k in sources],
                                "premises": [f"synthetic premise {k}" for k in sources]}]})
    assert "Created 1" in out, out
    allowed = set().union(*(m.fact_days[k] for k in sources)) if sources else set()
    # Premises with a real time give the newest of them; none at all gives "date unknown".
    known = allowed - {UNKNOWN}
    m.fact_days["D0"] = known if known else {UNKNOWN}


async def _bad_labels(m: Member, now: dt.datetime, state: str) -> tuple[list[str], int]:
    """Labels of a recall with a query and of the no-query overview."""
    out = await hc.hybrid_peer_context(m.ws, observer="u", observed="u", query="synthetic garden note message",
                                       embedding=None, reference_time=now, max_tokens=40000,
                                       skip_recent_messages=0)
    if hasattr(hc, "overview_peer_context"):
        overview = await hc.overview_peer_context(m.ws, observer="u", observed="u", reference_time=now,
                                                  max_tokens=40000)
        out += "\n" + "\n".join(f"{line} OVERVIEW" for line in overview.splitlines())
    bad: list[str] = []
    seen = 0
    today = _day(now)
    for line in out.splitlines():
        got = LINE.match(line)
        if not got:
            continue
        label = got.group(1)
        label = UNKNOWN if label == UNKNOWN else label.split(",")[0].split(" to ")[0]
        key = got.group(2)
        allowed = {m.msg_day[key]} if key.startswith("M") else m.fact_days.get(key, set())
        seen += 1
        if label not in allowed:
            why = "INGEST DAY" if label == today else "wrong day"
            where = " (overview)" if line.endswith(" OVERVIEW") else ""
            bad.append(f"{state}{where}: {key} shows {label} ({why}); allowed {sorted(allowed)}")
    return bad, seen


@settings(max_examples=EXAMPLES, deadline=None, database=None,
          suppress_health_check=[HealthCheck.function_scoped_fixture, HealthCheck.too_slow])
@given(shape=member_shape)
@pytest.mark.asyncio
async def test_every_recall_date_is_the_date_the_member_said_it(
    db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch, shape: dict
):
    # Supersede's marker path, without the model's judgement: recorded_at is written as in
    # production; closes need the model and do not move a said time.
    monkeypatch.setattr(app_settings.TEMPORAL, "SUPERSEDE_ENABLED", False)
    now = dt.datetime.now(dt.UTC)
    m = await _ingest(db_session, shape, now)
    problems: list[str] = []
    shown = 0

    async def check(state: str) -> None:
        nonlocal shown
        bad, seen = await _bad_labels(m, now, state)
        problems.extend(bad)
        shown += seen

    await check("before supersede")
    with monkeypatch.context() as mp:  # mid-backlog: one run of a few rows
        mp.setattr(app_settings.TEMPORAL, "SUPERSEDE_ROWS_PER_CALL", shape["mid_rows"])
        mp.setattr(T, "max_runs", lambda: 1)
        await T.apply_temporal_backlog(m.ws, observer="u", observed="u")
    await check("mid-backlog")
    await T.apply_temporal_backlog(m.ws, observer="u", observed="u")
    await check("settled")
    await _dream(m, shape["dream_sources"])
    await check("after dream, before supersede")
    await T.apply_temporal_backlog(m.ws, observer="u", observed="u")
    await check("after dream, settled")
    assert shown > 0
    ingest = sum("INGEST DAY" in p for p in problems)
    assert not problems, (f"{len(problems)} wrong date labels of {shown} shown ({ingest} show the ingest day):\n"
                          + "\n".join(problems[:20]))
