"""GET /health names the fork commit the deploy built (HONCHO_COMMIT), so a caller can record it."""

import pytest
from fastapi.testclient import TestClient


def test_health_reports_the_deployed_fork_commit(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HONCHO_COMMIT", "a" * 40)
    assert client.get("/health").json() == {"status": "ok", "commit": "a" * 40}


def test_health_says_null_without_a_commit(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("HONCHO_COMMIT", raising=False)
    assert client.get("/health").json() == {"status": "ok", "commit": None}
