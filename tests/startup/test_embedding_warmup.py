"""The API's embedding warm-up: one call before it takes traffic, never a failed start."""

import asyncio
import logging

import pytest
from fastapi.testclient import TestClient

from src import main as main_module
from src.config import settings
from src.startup import embedding_warmup as W


@pytest.mark.asyncio
async def test_a_warm_call_that_answers_logs_ok(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture):
    calls: list[str] = []

    async def embed(text: str) -> list[float]:
        calls.append(text)
        return [0.0]

    monkeypatch.setattr(W.embedding_client, "embed", embed)
    with caplog.at_level(logging.INFO, logger=W.__name__):
        assert await W.warm_embedding_client(1.0) is True
    assert calls == [W.WARM_TEXT]
    assert "embedding warm-up: ok" in caplog.text


@pytest.mark.asyncio
async def test_a_slow_warm_call_is_cut_at_the_timeout_and_the_start_goes_on(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    async def embed(text: str) -> list[float]:
        await asyncio.sleep(10)
        return [0.0]

    monkeypatch.setattr(W.embedding_client, "embed", embed)
    with caplog.at_level(logging.WARNING, logger=W.__name__):
        assert await W.warm_embedding_client(0.05) is False
    assert "TimeoutError" in caplog.text and "serving anyway" in caplog.text


@pytest.mark.asyncio
async def test_a_failed_warm_call_is_logged_and_the_start_goes_on(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    async def embed(text: str) -> list[float]:
        raise ConnectionError("no route")

    monkeypatch.setattr(W.embedding_client, "embed", embed)
    with caplog.at_level(logging.WARNING, logger=W.__name__):
        assert await W.warm_embedding_client(1.0) is False
    assert "ConnectionError" in caplog.text


@pytest.mark.parametrize("enabled", [True, False])
def test_the_api_warms_before_it_serves_only_when_turned_on(
    db_engine, monkeypatch: pytest.MonkeyPatch, enabled: bool  # pyright: ignore[reportUnusedParameter]
):
    order: list[str] = []

    async def warm() -> bool:
        order.append("warm")
        return True

    async def skip(*_a, **_k) -> None:
        return None

    for name in ("validate_embedding_schema", "validate_tenant_isolation", "validate_queue_item_batches"):
        monkeypatch.setattr(main_module, name, skip)
    monkeypatch.setattr(main_module, "warm_embedding_client", warm)
    monkeypatch.setattr(settings.EMBEDDING, "WARM_ON_STARTUP", enabled)
    main_module.app.openapi_schema = None
    with TestClient(main_module.app):
        order.append("serving")
    assert order == (["warm", "serving"] if enabled else ["serving"])


def test_the_sam_config_turns_the_warm_up_on():
    import tomllib
    from pathlib import Path

    cfg = tomllib.loads((Path(__file__).parents[2] / "sam" / "config.toml").read_text())
    assert cfg["embedding"]["WARM_ON_STARTUP"] is True
    assert 0 < cfg["embedding"]["WARM_TIMEOUT_S"] <= 120
