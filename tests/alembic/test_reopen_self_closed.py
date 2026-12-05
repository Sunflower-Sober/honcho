"""Revision a7d3c9e1f5b2 reopens facts closed by themselves or in a cycle (two and three rows), puts them
back to pending, leaves real closes alone, survives a writer that self-closes a row while it
runs, and a second run changes nothing."""

from __future__ import annotations

import logging
import logging.config

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import Engine, text

from src.config import settings

REVISION = "a7d3c9e1f5b2"
DOWN_REVISION = "e8b4c2d6f1a3"


def _id(name: str) -> str:
    """Document ids are 21 characters."""
    return name.ljust(21, "_")


@pytest.fixture
def log(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> pytest.LogCaptureFixture:
    # migrations/env.py reconfigures logging from alembic.ini, which drops caplog's handler.
    monkeypatch.setattr(logging.config, "fileConfig", lambda *_a, **_k: None)
    return caplog


def _seed(alembic_engine: Engine) -> None:
    schema = settings.DB.SCHEMA
    rows = [
        # id, workspace, superseded_by (None: open)
        ("self-a", "w1", "self-a"),
        ("cyc-a", "w2", "cyc-b"),  # two facts of one message, each closing the other
        ("cyc-b", "w2", "cyc-a"),
        ("tri-a", "w3", "tri-b"),  # a three-row cycle
        ("tri-b", "w3", "tri-c"),
        ("tri-c", "w3", "tri-a"),
        ("old-c", "w1", "new-c"),  # a real close: stays closed
        ("new-c", "w1", None),
        ("open-d", "w2", None),
    ]
    with alembic_engine.begin() as conn:
        conn.execute(
            text("SET LOCAL session_replication_role = replica")
        )  # no FK rows needed
        for rid, ws, by in rows:
            conn.execute(
                text(
                    f'INSERT INTO "{schema}".documents (tenant_id, id, content, workspace_name,'
                    + " observer, observed, level, valid_to, superseded_by, recorded_at)"
                    + " VALUES ('default', :id, :id, :ws, 'u', 'u', 'explicit',"
                    + " CASE WHEN CAST(:by AS text) IS NOT NULL THEN now() END, :by, now())"
                ),
                {"id": _id(rid), "ws": ws, "by": _id(by) if by else None},
            )


def _state(alembic_engine: Engine) -> dict[str, tuple[bool, bool]]:
    """id -> (open, pending)."""
    schema = settings.DB.SCHEMA
    with alembic_engine.connect() as conn:
        return {
            r[0]: (r[1], r[2])
            for r in conn.execute(
                text(
                    "SELECT rtrim(id, '_'), valid_to IS NULL AND superseded_by IS NULL,"
                    + f' recorded_at IS NULL FROM "{schema}".documents'
                )
            ).all()
        }


def test_reopens_self_and_cycle_closes_only(
    alembic_cfg: Config, alembic_engine: Engine, log: pytest.LogCaptureFixture
) -> None:
    command.upgrade(alembic_cfg, DOWN_REVISION)
    _seed(alembic_engine)
    command.upgrade(alembic_cfg, REVISION)
    assert _state(alembic_engine) == {
        "self-a": (True, True),  # reopened and pending again: the judge sees it again
        "cyc-a": (True, True),
        "cyc-b": (True, True),
        "tri-a": (True, True),
        "tri-b": (True, True),
        "tri-c": (True, True),
        "old-c": (False, False),
        "new-c": (True, False),
        "open-d": (True, False),
    }
    assert any(
        "self=1 cycle2=2 cycle3to10=3 workspaces=3 self_left_after=0" in m
        for m in log.messages
    ), log.messages

    command.downgrade(alembic_cfg, DOWN_REVISION)  # a no-op
    log.clear()
    command.upgrade(alembic_cfg, REVISION)
    assert any(
        "self=0 cycle2=0 cycle3to10=0 workspaces=0 self_left_after=0" in m
        for m in log.messages
    ), log.messages


def test_a_self_close_written_while_it_runs_does_not_fail_the_deploy(
    alembic_cfg: Config, alembic_engine: Engine, log: pytest.LogCaptureFixture
) -> None:
    """The old deriver keeps writing during the deploy. Stand-in: a trigger that self-closes
    another row right after the migration's update. It is counted as information; the
    migration does not fail."""
    schema = settings.DB.SCHEMA
    command.upgrade(alembic_cfg, DOWN_REVISION)
    _seed(alembic_engine)
    with alembic_engine.begin() as conn:
        conn.execute(
            text(
                f'CREATE FUNCTION "{schema}".late_self_close() RETURNS trigger LANGUAGE plpgsql AS $$'
                + f' BEGIN UPDATE "{schema}".documents SET valid_to = now(), superseded_by = id'
                + f" WHERE id = '{_id('new-c')}' AND superseded_by IS NULL; RETURN NULL; END $$"
            )
        )
        conn.execute(
            text(
                f'CREATE TRIGGER late_self_close AFTER UPDATE ON "{schema}".documents'
                + " FOR EACH STATEMENT WHEN (pg_trigger_depth() = 0)"
                + f' EXECUTE FUNCTION "{schema}".late_self_close()'
            )
        )
    command.upgrade(alembic_cfg, REVISION)
    assert any(
        "self=1 cycle2=2 cycle3to10=3 workspaces=3 self_left_after=1" in m
        for m in log.messages
    ), log.messages


def test_the_statement_gets_30_minutes_and_the_limit_is_restored(
    alembic_cfg: Config, alembic_engine: Engine, log: pytest.LogCaptureFixture
) -> None:
    """env.py's 5-minute statement_timeout could abort the walk at production size; the
    statement runs under 30 minutes, and later revisions get the earlier limit back."""
    schema = settings.DB.SCHEMA
    command.upgrade(alembic_cfg, DOWN_REVISION)
    _seed(alembic_engine)
    with alembic_engine.begin() as conn:
        conn.execute(text(f'CREATE TABLE "{schema}".seen_timeouts (v text)'))
        conn.execute(
            text(
                f'CREATE FUNCTION "{schema}".record_timeout() RETURNS trigger LANGUAGE plpgsql AS $$'
                + f" BEGIN INSERT INTO \"{schema}\".seen_timeouts VALUES (current_setting('statement_timeout'));"
                + " RETURN NULL; END $$"
            )
        )
        conn.execute(
            text(
                f'CREATE TRIGGER record_timeout AFTER UPDATE ON "{schema}".documents'
                + f' FOR EACH STATEMENT EXECUTE FUNCTION "{schema}".record_timeout()'
            )
        )
    command.upgrade(alembic_cfg, REVISION)
    with alembic_engine.connect() as conn:
        seen = conn.scalars(text(f'SELECT v FROM "{schema}".seen_timeouts')).all()
        after = conn.scalar(text("SHOW statement_timeout"))
    assert seen == ["30min"]
    assert after != "30min"
