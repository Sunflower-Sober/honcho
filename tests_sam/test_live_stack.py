"""End to end on a running fork stack (sam/compose.yml), with real LLM calls on synthetic
messages. Skipped unless HONCHO_FORK_URL is set, e.g.

    HONCHO_FORK_URL=http://127.0.0.1:8920 HONCHO_FORK_DB=postgresql://postgres:postgres@127.0.0.1:8921/postgres \
        .venv/bin/python -m pytest -p no:xdist tests_sam/test_live_stack.py

Checks: a job change closes the old job fact (supersede), "3 weeks sober" gets its start
date, and a misspelt name in the query still finds the sponsor (fuzzy + hybrid recall).
"""

import os
import time
import uuid

import httpx
import psycopg
import pytest

URL = os.environ.get("HONCHO_FORK_URL")
DB = os.environ.get("HONCHO_FORK_DB", "postgresql://postgres:postgres@127.0.0.1:8921/postgres")
pytestmark = pytest.mark.skipif(not URL, reason="needs a running fork stack (HONCHO_FORK_URL)")

MESSAGES = [
    ("2026-01-05T18:00:00Z", "user", "I work at the call centre on Dale Street and it is draining me."),
    ("2026-01-05T18:01:00Z", "sam", "That sounds tiring. What helps after a shift?"),
    ("2026-01-05T18:05:00Z", "user", "My sponsor Marcus wants me to call him every evening after work."),
    ("2026-02-10T09:00:00Z", "user", "I've been 3 weeks sober now and I feel clearer."),
    ("2026-02-10T09:01:00Z", "sam", "Three weeks is real progress."),
    ("2026-03-04T12:00:00Z", "user", "Big news: I quit the call centre. I started a new job at the bakery on Monday."),
    ("2026-03-04T12:01:00Z", "sam", "Congratulations on the bakery job!"),
]


def wait_queue(http: httpx.Client, ws: str, session: str, timeout: float = 300) -> None:
    deadline = time.monotonic() + timeout
    quiet = 0
    while time.monotonic() < deadline:
        q = http.get(f"/workspaces/{ws}/queue/status", params={"session_id": session}).json()
        busy = q.get("pending_work_units", 0) + q.get("in_progress_work_units", 0)
        quiet = quiet + 1 if busy == 0 else 0
        if quiet >= 3:
            return
        time.sleep(3)
    raise TimeoutError("queue did not drain")


def test_temporal_layer_end_to_end():
    run = uuid.uuid4().hex[:8]
    ws, user, sam = "sam-live-test", f"u-{run}", f"sam-{run}"
    http = httpx.Client(base_url=f"{URL}/v3", timeout=120)
    http.post("/workspaces", json={"id": ws}).raise_for_status()
    for pid, observe in ((user, True), (sam, False)):
        http.post(f"/workspaces/{ws}/peers", json={"id": pid, "configuration": {"observe_me": observe}}).raise_for_status()
    by_day: dict[str, list[dict]] = {}
    for ts, role, text in MESSAGES:
        by_day.setdefault(ts[:10], []).append(
            {"content": text, "peer_id": user if role == "user" else sam, "created_at": ts})
    for day, rows in by_day.items():  # one session per day, in time order, like the bench
        session = f"s-{run}-{day}"
        http.post(f"/workspaces/{ws}/sessions", json={"id": session, "peers": {user: {}, sam: {}}}).raise_for_status()
        http.post(f"/workspaces/{ws}/sessions/{session}/messages", json={"messages": rows}).raise_for_status()
        wait_queue(http, ws, session)

    with psycopg.connect(DB) as conn:
        rows = conn.execute(
            "SELECT id, content, valid_from, valid_to, recorded_at, superseded_by FROM documents "
            "WHERE workspace_name = %s AND observed = %s AND deleted_at IS NULL",
            (ws, user),
        ).fetchall()
    assert rows, "no conclusions"
    assert all(r[4] is not None for r in rows), "every conclusion has recorded_at"
    centre = [r for r in rows if "call centre" in r[1].lower() and "quit" not in r[1].lower()]
    assert any(r[3] is not None and r[5] for r in centre), [(r[1], r[3]) for r in rows]
    sober = [r for r in rows if "sober" in r[1].lower()]
    assert any(r[2].date().isoformat() == "2026-01-20" or "2026-01-20" in r[1] for r in sober), [r[1] for r in sober]

    ctx = http.get(f"/workspaces/{ws}/peers/{user}/context", params={
        "search_query": "did Marcuss ring you back", "retrieval": "hybrid",
        "reference_time": "2026-03-06T10:00:00Z", "max_tokens": 400, "skip_recent_messages": 0}).json()
    text = ctx["representation"] or ""
    assert "Marcus" in text, text
    assert "Earlier facts" in text or "Current facts" in text
    params = {"search_query": "did Marcuss ring you back", "retrieval": "hybrid",
              "reference_time": "2026-03-06T10:00:00Z", "max_tokens": 400, "skip_recent_messages": 0}
    posted = http.post(f"/workspaces/{ws}/peers/{user}/context", json=params)
    posted.raise_for_status()
    assert posted.json() == ctx, "POST context returns what GET returns"
    assert http.post(f"/workspaces/{ws}/peers/{user}/context", json={"bogus": 1}).status_code == 422


def test_supersede_runs_once_over_a_backlog():
    """Every day's messages go in at once (a backfill): the temporal step defers while work for
    the peer waits, then the last batch judges the whole backlog, and an earlier fact of the
    same backlog can still be closed by a later one."""
    run = uuid.uuid4().hex[:8]
    ws, user, sam = "sam-live-test", f"u-{run}", f"sam-{run}"
    http = httpx.Client(base_url=f"{URL}/v3", timeout=120)
    http.post("/workspaces", json={"id": ws}).raise_for_status()
    for pid, observe in ((user, True), (sam, False)):
        http.post(f"/workspaces/{ws}/peers", json={"id": pid, "configuration": {"observe_me": observe}}).raise_for_status()
    by_day: dict[str, list[dict]] = {}
    for ts, role, text in MESSAGES:
        by_day.setdefault(ts[:10], []).append(
            {"content": text, "peer_id": user if role == "user" else sam, "created_at": ts})
    sessions = []
    for day, rows in by_day.items():
        session = f"s-{run}-{day}"
        sessions.append(session)
        http.post(f"/workspaces/{ws}/sessions", json={"id": session, "peers": {user: {}, sam: {}}}).raise_for_status()
        http.post(f"/workspaces/{ws}/sessions/{session}/messages", json={"messages": rows}).raise_for_status()
    for session in sessions:
        wait_queue(http, ws, session)
    with psycopg.connect(DB) as conn:
        rows = conn.execute(
            "SELECT id, content, valid_from, valid_to, recorded_at, superseded_by FROM documents "
            "WHERE workspace_name = %s AND observed = %s AND deleted_at IS NULL",
            (ws, user),
        ).fetchall()
    assert rows and all(r[4] is not None for r in rows), "no conclusion left pending"
    centre = [r for r in rows if "call centre" in r[1].lower() and "quit" not in r[1].lower()]
    assert any(r[3] is not None and r[5] for r in centre), [(r[1], r[3]) for r in rows]


def test_single_message_is_processed_without_waiting():
    """Live-style traffic: one message into an empty queue. The deferral groups only work that is
    already queued for the peer and never waits for more, so the new conclusions get their
    temporal pass in the same batch: when the queue is empty, none is pending. Prints the time
    from the POST to the first conclusion with recorded_at (enqueue to facts written)."""
    run = uuid.uuid4().hex[:8]
    ws, user, sam = "sam-live-test", f"u-{run}", f"sam-{run}"
    http = httpx.Client(base_url=f"{URL}/v3", timeout=120)
    http.post("/workspaces", json={"id": ws}).raise_for_status()
    for pid, observe in ((user, True), (sam, False)):
        http.post(f"/workspaces/{ws}/peers", json={"id": pid, "configuration": {"observe_me": observe}}).raise_for_status()
    timings = []
    for i, (ts, _, text) in enumerate(m for m in MESSAGES if m[1] == "user"):
        session = f"s-{run}-{i}"
        http.post(f"/workspaces/{ws}/sessions", json={"id": session, "peers": {user: {}, sam: {}}}).raise_for_status()
        with psycopg.connect(DB) as conn:
            before = conn.execute("SELECT count(*) FROM documents WHERE workspace_name = %s AND observed = %s",
                                  (ws, user)).fetchone()[0]
        t0 = time.monotonic()
        http.post(f"/workspaces/{ws}/sessions/{session}/messages",
                  json={"messages": [{"content": text, "peer_id": user, "created_at": ts}]}).raise_for_status()
        written = None
        while time.monotonic() - t0 < 300:
            with psycopg.connect(DB) as conn:
                n = conn.execute("SELECT count(*) FROM documents WHERE workspace_name = %s AND observed = %s "
                                 "AND recorded_at IS NOT NULL", (ws, user)).fetchone()[0]
            if n > before:
                written = time.monotonic() - t0
                break
            time.sleep(0.5)
        wait_queue(http, ws, session)
        with psycopg.connect(DB) as conn:
            pending = conn.execute("SELECT count(*) FROM documents WHERE workspace_name = %s AND observed = %s "
                                   "AND deleted_at IS NULL AND recorded_at IS NULL", (ws, user)).fetchone()[0]
        assert pending == 0, "a single message's conclusions were left for a later batch"
        if written is not None:
            timings.append(written)
    assert timings, "no conclusion was written"
    print(f"enqueue to facts written, s: {[round(t, 1) for t in timings]}")
