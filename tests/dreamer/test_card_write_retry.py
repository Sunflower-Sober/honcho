# pyright: reportPrivateUsage=false
"""A card write that saves nothing gets a clear error and, in a card dream, one retry.

DB-free: the empty-write paths return before any database work, and the
specialist runs with its LLM call and DB access patched out.
"""

import asyncio
import logging
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest

from src.config import settings
from src.dreamer.specialists import (
    CardRefreshSpecialist,
    DeductionSpecialist,
    card_write_retry_nudge,
    log_empty_card_writes,
)
from src.llm import HonchoLLMCallResponse
from src.utils.agent_tools import (
    ToolContext,
    _handle_edit_peer_card,
    _handle_update_peer_card,
)
from src.utils.types import ToolResult


def _ctx() -> ToolContext:
    return ToolContext(
        workspace_name="w",
        observer="obs",
        observed="peer-hash",
        session_name=None,
        current_messages=None,
        include_observation_ids=True,
        db_lock=asyncio.Lock(),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("content", [[], [""], ["  ", "\n"], ""])
async def test_update_with_no_entries_says_what_was_empty_and_marks_it(
    content: Any,
):
    result = await _handle_update_peer_card(_ctx(), {"content": content})

    assert isinstance(result, ToolResult)
    assert result.content.startswith("Not saved")
    assert "held no entries" in result.content
    # The model is shown the expected shape, so it can send it right.
    assert "list of strings" in result.content
    assert "`IDENTITY: `" in result.content
    assert result.metadata == {
        "peer_card_updated": False,
        "peer_card_empty_write": True,
        "rejected_count": 0,
    }


@pytest.mark.asyncio
async def test_update_with_only_rejected_entries_lists_them_and_marks_it():
    result = await _handle_update_peer_card(
        _ctx(), {"content": ["TRAIT: Calm", "no prefix"]}
    )

    assert isinstance(result, ToolResult)
    assert "Rejected all 2 entries" in result.content
    assert "'TRAIT: Calm'" in result.content
    assert result.metadata["peer_card_empty_write"] is True
    assert result.metadata["rejected_count"] == 2


@pytest.mark.asyncio
async def test_update_with_no_content_marks_it():
    result = await _handle_update_peer_card(_ctx(), {})

    assert isinstance(result, ToolResult)
    assert "no `content`" in result.content
    assert result.metadata["peer_card_empty_write"] is True


@pytest.mark.asyncio
async def test_edit_with_nothing_to_add_marks_it():
    result = await _handle_edit_peer_card(_ctx(), {"add": [" "]})

    assert isinstance(result, ToolResult)
    assert result.content.startswith("Not saved")
    assert result.metadata["peer_card_empty_write"] is True


def _call(
    name: str, meta: dict[str, Any], result: str = "r", **extra: Any
) -> dict[str, Any]:
    return {
        "tool_name": name,
        "tool_input": {},
        "tool_result": result,
        "tool_result_metadata": meta,
        **extra,
    }


_EMPTY = {
    "peer_card_updated": False,
    "peer_card_empty_write": True,
    "rejected_count": 0,
}
_SAVED = {"peer_card_updated": True, "facts_count": 3, "rejected_count": 0}


def test_nudge_after_an_empty_card_write_quotes_the_error():
    nudge = card_write_retry_nudge(
        [
            _call("search_memory", {}),
            _call("update_peer_card", _EMPTY, result="Not saved: held no entries"),
        ]
    )
    assert nudge is not None
    assert "Not saved: held no entries" in nudge
    assert "`update_peer_card`" in nudge


@pytest.mark.parametrize(
    "calls",
    [
        [],
        [_call("search_memory", {})],
        # An earlier write saved the card.
        [_call("update_peer_card", _SAVED), _call("update_peer_card", _EMPTY)],
        # The last write failed for another reason, which it already explained.
        [_call("edit_peer_card", _EMPTY), _call("edit_peer_card", {})],
    ],
)
def test_no_nudge_unless_the_card_writes_all_came_to_nothing(
    calls: list[dict[str, Any]],
):
    assert card_write_retry_nudge(calls) is None


def test_each_empty_write_is_logged_with_retry_fields(
    caplog: pytest.LogCaptureFixture,
):
    calls = [
        _call("update_peer_card", {**_EMPTY, "rejected_count": 2}),
        _call("update_peer_card", _SAVED, write_retry=True),
    ]
    with caplog.at_level(logging.INFO, logger="src.dreamer.specialists"):
        count = log_empty_card_writes(
            calls,
            specialist="card_refresh",
            observed="peer-hash",
            trigger="omni_left_no_card",
        )

    assert count == 1
    lines = [
        r.getMessage()
        for r in caplog.records
        if "peer_card_empty_write" in r.getMessage()
    ]
    assert lines == [
        "peer_card_empty_write specialist=card_refresh observed=peer-hash "
        + "trigger=omni_left_no_card tool=update_peer_card rejected=2 retry=false "
        + "retry_wrote_card=true"
    ]


async def _llm_kwargs(specialist: Any) -> dict[str, Any]:
    llm_call = AsyncMock(
        return_value=HonchoLLMCallResponse(
            content="DONE", input_tokens=1, output_tokens=1, finish_reasons=["stop"]
        )
    )
    with (
        patch("src.dreamer.specialists.tracked_db") as tracked_db,
        patch("src.dreamer.specialists.crud.get_peer", new=AsyncMock()),
        patch("src.dreamer.specialists.crud.get_peer_card", new=AsyncMock()),
        patch(
            "src.dreamer.specialists.create_tool_executor",
            new=AsyncMock(return_value=AsyncMock()),
        ),
        patch("src.dreamer.specialists.honcho_llm_call", new=llm_call),
    ):
        tracked_db.return_value.__aenter__.return_value = AsyncMock()
        await specialist.run(
            workspace_name="w", observer="alice", observed="alice", session_name=None
        )
    return dict(llm_call.call_args.kwargs)


@pytest.mark.asyncio
@pytest.mark.parametrize("rebuild", [False, True])
async def test_card_refresh_asks_for_the_write_retry(
    rebuild: bool, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(settings.METRICS, "ENABLED", False)
    kwargs = await _llm_kwargs(CardRefreshSpecialist(rebuild=rebuild))
    assert kwargs["write_retry"] is card_write_retry_nudge
    assert kwargs["final_call_tools"]


@pytest.mark.asyncio
async def test_deduction_does_not_retry_card_writes(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(settings.METRICS, "ENABLED", False)
    monkeypatch.setattr(settings.DREAM, "BUDGET_ENABLED", True)
    kwargs = await _llm_kwargs(DeductionSpecialist())
    assert kwargs["write_retry"] is None
