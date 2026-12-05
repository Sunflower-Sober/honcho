"""One JSON log line per request: route template and timings, never ids or text."""

import contextlib
import json

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text

from src import request_log
from src.db import engine, read_engine
from src.models import Peer, Workspace


def test_request_line_has_timings_and_no_ids(
    client: TestClient,
    sample_data: tuple[Workspace, Peer],
    capsys: pytest.CaptureFixture[str],
) -> None:
    workspace, peer = sample_data
    secret_query = "private-user-words"
    capsys.readouterr()
    client.get(
        f"/v3/workspaces/{workspace.name}/peers/{peer.name}/card",
        params={"q": secret_query},
    )
    lines = [ln for ln in capsys.readouterr().out.splitlines() if '"event"' in ln]
    assert len(lines) == 1
    entry = json.loads(lines[0])
    assert entry["event"] == "request"
    assert entry["severity"] == "INFO"
    assert entry["method"] == "GET"
    assert entry["route"] == "/v3/workspaces/{workspace_id}/peers/{peer_id}/card"
    assert entry["message"] == "request GET " + entry["route"] + " 200"
    assert {"status", "ms", "db_ms", "db_calls", "embed_ms", "embed_calls"} <= set(
        entry
    )
    for value in (workspace.name, peer.name, secret_query):
        assert value not in lines[0]


@pytest.mark.asyncio
async def test_db_time_counts_on_the_write_and_the_read_engine() -> None:
    stats, token = request_log.start()
    try:
        for eng in (engine, read_engine):
            async with eng.connect() as conn:
                await conn.execute(text("SELECT 1"))
    finally:
        request_log.finish(token)
    assert stats.db_calls == 2


def _request_lines(out: str) -> list[dict[str, object]]:
    return [json.loads(ln) for ln in out.splitlines() if '"event"' in ln]


def test_unmatched_route_logs_unknown_once(
    client: TestClient, capsys: pytest.CaptureFixture[str]
) -> None:
    capsys.readouterr()
    assert client.get("/v3/no-such-route-here").status_code == 404
    (entry,) = _request_lines(capsys.readouterr().out)
    assert entry["route"] == "unknown"
    assert entry["status"] == 404


def test_exception_logs_500_once(
    client: TestClient,
    sample_data: tuple[Workspace, Peer],
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace, peer = sample_data

    async def boom(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("boom")

    monkeypatch.setattr("src.routers.peers.crud.get_peer_card", boom)
    capsys.readouterr()
    with contextlib.suppress(RuntimeError):  # the test client re-raises server errors
        client.get(f"/v3/workspaces/{workspace.name}/peers/{peer.name}/card")
    (entry,) = _request_lines(capsys.readouterr().out)
    assert entry["status"] == 500
    assert entry["route"] == "/v3/workspaces/{workspace_id}/peers/{peer_id}/card"
