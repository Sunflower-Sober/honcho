"""A conclusion whose supersede run failed MAX_ATTEMPTS times is marked done without a check:
each one is logged at WARNING with its ids and reason, and counted by reason."""

import logging

import httpx
from pydantic import BaseModel, ValidationError

from src.config import settings
from src.crud import temporal_facts as T
from src.telemetry.prometheus.metrics import temporal_supersede_given_up_counter


class _M(BaseModel):
    x: int


def _validation_error() -> ValidationError:
    try:
        _M.model_validate_json("{")
    except ValidationError as e:
        return e
    raise AssertionError


def test_failure_reason():
    assert T.failure_reason(_validation_error()) == "json_invalid"
    assert T.failure_reason(TimeoutError()) == "timeout"
    assert T.failure_reason(TimeoutError()) == "timeout"
    assert T.failure_reason(httpx.ReadTimeout("t")) == "timeout"
    req = httpx.Request("POST", "https://x")
    assert T.failure_reason(httpx.HTTPStatusError("500", request=req, response=httpx.Response(500, request=req))) == "http"
    try:
        try:
            raise _validation_error()
        except ValidationError as inner:
            raise RuntimeError("retries exhausted") from inner
    except RuntimeError as outer:
        assert T.failure_reason(outer) == "json_invalid"  # the cause decides
    assert T.failure_reason(KeyError("k")) == "other"
    assert set(T.GIVE_UP_REASONS) == {"json_invalid", "timeout", "http", "other"}


def _count(reason: str) -> float:
    """This process's namespace only: tests/telemetry/test_metric_zero_init.py creates children
    of the same counter under other namespaces, at 0, and the first match was one of those."""
    for metric in temporal_supersede_given_up_counter.collect():
        for s in metric.samples:
            if (s.name.endswith("_total") and s.labels.get("reason") == reason
                    and s.labels.get("namespace") == settings.METRICS.NAMESPACE):
                return s.value
    return 0.0


def test_give_up_logs_each_row_and_counts(caplog):
    before = _count("json_invalid")
    with caplog.at_level(logging.WARNING, logger="src.crud.temporal_facts"):
        T.give_up([("doc-a", 3), ("doc-b", 3)], reason="json_invalid", workspace_name="ws", observer="o", observed="u")
    lines = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(lines) == 2
    assert all("WITHOUT a supersede check" in m and "ws/o/u" in m and "json_invalid" in m for m in lines)
    assert {"doc-a", "doc-b"} == {m.split()[2] for m in lines}
    assert _count("json_invalid") == before + 2
    T.give_up([], reason="timeout", workspace_name="ws", observer="o", observed="u")  # nothing to count
