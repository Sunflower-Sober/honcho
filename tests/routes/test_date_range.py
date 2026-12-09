"""a client date Python or Postgres can't hold is a 422, never a 5xx.

The fuzz suite failed now and then with "date value out of range" on ingest and on
representation: a time like 0001-01-01T00:00+05:00 is year 0 in UTC (Python raises
OverflowError when it converts it; Postgres stores it as a B.C. date that psycopg can't read
back), and a message on 0001-01-01 broke the day arithmetic of every later recall of its
peer. Each case below sends one of those inputs explicitly, so it fails every time on the
code before the fix. The accepted range is years 1000 to 8999 (src/utils/time_bounds.py).
"""

from __future__ import annotations

import datetime as dt
import io
from typing import Any

import pytest
from fastapi.testclient import TestClient
from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st
from nanoid import generate as generate_nanoid

from src.models import Peer, Workspace
from src.utils.time_bounds import in_range

BAD = [
    "0001-01-01T00:00:00+05:00",  # year 0 in UTC
    "9999-12-31T23:00:00-05:00",  # year 10000 in UTC
    "0001-01-01T00:00:00Z",  # the day before it overflows
    "9999-12-31T23:59:59Z",
    "0999-12-31T23:59:59Z",
    "9000-01-01T00:00:00Z",
]
GOOD = ["1000-01-01T00:00:00Z", "8999-12-31T23:59:59Z", "2026-12-09T05:00:00+02:00"]

PROPERTY = settings(
    derandomize=True,
    database=None,
    max_examples=60,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture, HealthCheck.too_slow],
)


def _says_range(response: Any) -> None:
    assert response.status_code == 422, response.text
    assert "between 1000-01-01 and 9000-01-01" in response.text, response.text


def _session(client: TestClient, ws: str, peer: str) -> str:
    name = str(generate_nanoid())
    r = client.post(
        f"/v3/workspaces/{ws}/sessions", json={"id": name, "peers": {peer: {}}}
    )
    assert r.status_code in (200, 201), r.text
    return name


@pytest.mark.parametrize("created_at", BAD)
def test_a_message_time_out_of_range_is_a_422(
    client: TestClient, sample_data: tuple[Workspace, Peer], created_at: str
) -> None:
    ws, peer = sample_data[0].name, sample_data[1].name
    session = _session(client, ws, peer)
    r = client.post(
        f"/v3/workspaces/{ws}/sessions/{session}/messages",
        json={
            "messages": [{"content": "hi", "peer_id": peer, "created_at": created_at}]
        },
    )
    _says_range(r)
    assert r.json()["detail"][0]["loc"][-1] == "created_at"


@pytest.mark.parametrize("created_at", BAD)
def test_an_uploaded_message_time_out_of_range_is_a_422(
    client: TestClient, sample_data: tuple[Workspace, Peer], created_at: str
) -> None:
    ws, peer = sample_data[0].name, sample_data[1].name
    session = _session(client, ws, peer)
    r = client.post(
        f"/v3/workspaces/{ws}/sessions/{session}/messages/upload",
        files={"file": ("note.txt", io.BytesIO(b"hello"), "text/plain")},
        data={"peer_id": peer, "created_at": created_at},
    )
    _says_range(r)


@pytest.mark.parametrize("field", ["created_at", "revised_at"])
@pytest.mark.parametrize("value", BAD)
def test_an_ingest_time_out_of_range_is_a_422(
    client: TestClient, auto_data: tuple[Workspace, Peer], field: str, value: str
) -> None:
    record = {
        "source": "discord",
        "source_instance": "guild1",
        "created_at": "2026-11-04T20:47:00Z",
        "container": {"id": "chan-1", "name": "dev"},
        "author": {"id": "user-1", "name": "Jessica"},
        "content": "synthetic note",
        field: value,
    }
    r = client.post(
        f"/v3/workspaces/{auto_data[0].name}/ingest", json={"records": [record]}
    )
    _says_range(r)


@pytest.mark.parametrize("joined_at", BAD[:3])
def test_a_join_time_out_of_range_is_a_422(
    client: TestClient, sample_data: tuple[Workspace, Peer], joined_at: str
) -> None:
    ws, peer = sample_data[0].name, sample_data[1].name
    r = client.post(
        f"/v3/workspaces/{ws}/sessions",
        json={"id": str(generate_nanoid()), "peers": {peer: {"joined_at": joined_at}}},
    )
    _says_range(r)


@pytest.mark.parametrize("reference_time", BAD[:3])
def test_a_reference_time_out_of_range_is_a_422(
    client: TestClient, sample_data: tuple[Workspace, Peer], reference_time: str
) -> None:
    ws, peer = sample_data[0].name, sample_data[1].name
    url = f"/v3/workspaces/{ws}/peers/{peer}/context"
    _says_range(client.get(url, params={"reference_time": reference_time}))
    _says_range(client.post(url, json={"reference_time": reference_time}))


@pytest.mark.parametrize("value", BAD[:3])
def test_a_filter_time_out_of_range_is_a_4xx(
    client: TestClient, sample_data: tuple[Workspace, Peer], value: str
) -> None:
    ws, peer = sample_data[0].name, sample_data[1].name
    session = _session(client, ws, peer)
    r = client.post(
        f"/v3/workspaces/{ws}/sessions/{session}/messages/list",
        json={"filters": {"created_at": {"gte": value}}},
    )
    assert 400 <= r.status_code < 500, r.text
    assert "out of range" in r.text
    r = client.post(
        f"/v3/workspaces/{ws}/peers/{peer}/representation",
        json={"filters": {"created_at": {"gte": value}}},
    )
    assert r.status_code < 500, r.text


@pytest.mark.parametrize("created_at", GOOD)
def test_a_message_at_the_edge_of_the_range_is_stored_and_recalled(
    client: TestClient, sample_data: tuple[Workspace, Peer], created_at: str
) -> None:
    """The newest message is recall's default "now": at the range's edges every read of the
    peer still works (on the old code a message on 0001-01-01 made them all 5xx)."""
    ws, peer = sample_data[0].name, sample_data[1].name
    session = _session(client, ws, peer)
    r = client.post(
        f"/v3/workspaces/{ws}/sessions/{session}/messages",
        json={
            "messages": [{"content": "hi", "peer_id": peer, "created_at": created_at}]
        },
    )
    assert r.status_code == 201, r.text
    base = f"/v3/workspaces/{ws}/peers/{peer}"
    assert client.get(f"{base}/context").status_code == 200
    assert (
        client.get(f"{base}/context", params={"retrieval": "hybrid"}).status_code == 200
    )
    assert client.post(f"{base}/representation", json={}).status_code == 200
    listed = client.post(
        f"/v3/workspaces/{ws}/sessions/{session}/messages/list", json={}
    )
    assert listed.status_code == 200, listed.text


offsets = st.integers(min_value=-(24 * 60 - 1), max_value=24 * 60 - 1).map(
    lambda m: dt.timezone(dt.timedelta(minutes=m))
)
times = st.builds(
    lambda t, tz: t.replace(tzinfo=tz),
    st.datetimes(
        min_value=dt.datetime(1, 1, 1), max_value=dt.datetime(9999, 12, 31, 23, 59)
    ),
    offsets,
)


@PROPERTY
@given(t=times)
@example(t=dt.datetime(1, 1, 1, tzinfo=dt.timezone(dt.timedelta(hours=5))))
@example(t=dt.datetime(9999, 12, 31, 23, tzinfo=dt.timezone(dt.timedelta(hours=-5))))
def test_any_message_and_ingest_time_is_stored_or_a_422(
    client: TestClient, auto_data: tuple[Workspace, Peer], t: dt.datetime
) -> None:
    ws, peer = auto_data[0].name, auto_data[1].name
    raw = t.isoformat()
    want = (201, 200) if in_range(t) else (422, 422)
    s = client.post(
        f"/v3/workspaces/{ws}/sessions", json={"id": "s-prop", "peers": {peer: {}}}
    )
    assert s.status_code in (200, 201), s.text
    r = client.post(
        f"/v3/workspaces/{ws}/sessions/s-prop/messages",
        json={"messages": [{"content": "hi", "peer_id": peer, "created_at": raw}]},
    )
    assert r.status_code == want[0], (raw, r.text)
    record = {
        "source": "discord",
        "source_instance": "guild1",
        "created_at": raw,
        "author": {"id": "user-1", "name": "Jessica"},
        "content": f"synthetic note {raw}",
    }
    r = client.post(f"/v3/workspaces/{ws}/ingest", json={"records": [record]})
    assert r.status_code == want[1], (raw, r.text)
    r = client.post(f"/v3/workspaces/{ws}/peers/{peer}/representation", json={})
    assert r.status_code == 200, (raw, r.text)
