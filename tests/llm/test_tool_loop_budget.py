# pyright: reportPrivateUsage=false, reportUnknownLambdaType=false, reportUnknownArgumentType=false, reportArgumentType=false
"""The `budget_line` option on `execute_tool_loop`."""

from __future__ import annotations

from typing import Any
from unittest.mock import patch

import pytest

from src.llm import tool_loop
from src.llm.errors import llm_retry_condition
from src.llm.messages import ChatMessage, UserMessage
from src.llm.runtime import AttemptPlan
from src.llm.tool_loop import execute_tool_loop
from src.llm.types import HonchoLLMCallResponse
from tests.llm.conftest import with_assistant_turn

_TOOLS = [{"name": "look", "description": "look", "input_schema": {"type": "object"}}]


def _make_plan() -> AttemptPlan:
    return AttemptPlan(
        provider="anthropic",
        model="claude-sonnet-4-5",
        client=object(),
        thinking_budget_tokens=None,
        reasoning_effort=None,
        selected_config=None,
        attempt=1,
        retry_attempts=1,
        is_fallback=False,
    )


def _response(tool_names: list[str]) -> HonchoLLMCallResponse[Any]:
    return with_assistant_turn(
        HonchoLLMCallResponse(
            content="" if tool_names else "done",
            input_tokens=10,
            output_tokens=5,
            cache_creation_input_tokens=0,
            cache_read_input_tokens=0,
            finish_reasons=["tool_use" if tool_names else "stop"],
            tool_calls_made=[
                {"id": f"t{i}", "name": name, "input": {}}
                for i, name in enumerate(tool_names)
            ],
        )
    )


class _ScriptedModel:
    """Replays one tool-call list per turn and snapshots the messages sent."""

    def __init__(self, turns: list[list[str]]) -> None:
        self.turns: list[list[str]] = list(turns)
        self.seen: list[list[ChatMessage]] = []

    async def __call__(self, *_args: Any, **kwargs: Any) -> HonchoLLMCallResponse[Any]:
        self.seen.append(list(kwargs["messages"]))
        return _response(self.turns.pop(0) if self.turns else [])


async def _echo_executor(name: str, _input: dict[str, Any]) -> str:
    return f"{name} result"


async def _run(model: _ScriptedModel, *, max_tool_iterations: int = 5, **kw: Any):
    """Run the tool loop with `model` standing in for the provider."""
    with patch.object(tool_loop, "honcho_llm_call_inner", new=model):
        return await execute_tool_loop(
            prompt="hi",
            max_tokens=64,
            messages=[
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "q"},
            ],
            tools=_TOOLS,
            tool_choice=None,
            tool_executor=_echo_executor,
            max_tool_iterations=max_tool_iterations,
            response_model=None,
            json_mode=False,
            temperature=None,
            stop_seqs=None,
            verbosity=None,
            enable_retry=False,
            retry_attempts=1,
            max_input_tokens=None,
            get_attempt_plan=_make_plan,
            before_retry_callback=lambda _r: None,
            retry_condition=llm_retry_condition(
                can_fall_back=False, retry_attempts=1, model="test/model"
            ),
            stream_final=kw.pop("stream_final", False),
            telemetry=None,
            **kw,
        )


def _user_texts(messages: list[ChatMessage]) -> list[str]:
    return [m.content for m in messages if isinstance(m, UserMessage)]


@pytest.mark.asyncio
async def test_budget_line_follows_each_round_of_tool_results() -> None:
    model = _ScriptedModel([["look"], ["look"], []])
    await _run(model, budget_line=lambda used, limit: f"used {used} of {limit}")

    assert _user_texts(model.seen[1])[-1] == "used 1 of 5"
    # Earlier lines stay put, so the prefix sent on the previous call is
    # unchanged and remains cacheable.
    assert _user_texts(model.seen[2])[-2:] == ["used 1 of 5", "used 2 of 5"]
    assert model.seen[2][: len(model.seen[1])] == model.seen[1]
    # The line is the last message the model sees.
    assert model.seen[2][-1] == UserMessage(content="used 2 of 5")


@pytest.mark.asyncio
async def test_none_from_budget_line_appends_nothing() -> None:
    model = _ScriptedModel([["look"], []])
    await _run(model, budget_line=lambda _used, _limit: None)
    assert _user_texts(model.seen[1]) == ["q"]


@pytest.mark.asyncio
async def test_no_budget_line_by_default() -> None:
    model = _ScriptedModel([["look"], []])
    await _run(model)
    assert _user_texts(model.seen[1]) == ["q"]


@pytest.mark.asyncio
async def test_hit_iteration_limit_only_when_the_loop_runs_out() -> None:
    stopped = await _run(_ScriptedModel([["look"], []]))
    assert stopped.hit_iteration_limit is False

    exhausted = await _run(
        _ScriptedModel([["look"], ["look"], []]), max_tool_iterations=2
    )
    assert exhausted.hit_iteration_limit is True


class _RecordingModel(_ScriptedModel):
    """Also records the tools offered on each call."""

    def __init__(self, turns: list[list[str]]) -> None:
        super().__init__(turns)
        self.tools_offered: list[list[str] | None] = []

    async def __call__(self, *args: Any, **kwargs: Any) -> HonchoLLMCallResponse[Any]:
        tools = kwargs.get("tools")
        self.tools_offered.append([t["name"] for t in tools] if tools else None)
        return await super().__call__(*args, **kwargs)


_WRITE_TOOL = {
    "name": "write",
    "description": "write",
    "input_schema": {"type": "object"},
}


@pytest.mark.asyncio
async def test_final_call_offers_only_the_final_call_tools_and_runs_them() -> None:
    """At the iteration limit, the final call offers only `final_call_tools` and runs
    the calls it makes.
    """
    executed: list[str] = []

    async def executor(name: str, _input: dict[str, Any]) -> str:
        executed.append(name)
        return "ok"

    # Two looking rounds hit the limit; the final call writes and also names
    # a tool it was not offered.
    model = _RecordingModel([["look"], ["look"], ["write", "look"]])
    with patch.object(tool_loop, "honcho_llm_call_inner", new=model):
        response = await execute_tool_loop(
            prompt="hi",
            max_tokens=64,
            messages=[{"role": "user", "content": "q"}],
            tools=[*_TOOLS, _WRITE_TOOL],
            tool_choice=None,
            tool_executor=executor,
            max_tool_iterations=2,
            response_model=None,
            json_mode=False,
            temperature=None,
            stop_seqs=None,
            verbosity=None,
            enable_retry=False,
            retry_attempts=1,
            max_input_tokens=None,
            get_attempt_plan=_make_plan,
            before_retry_callback=lambda _r: None,
            retry_condition=llm_retry_condition(
                can_fall_back=False, retry_attempts=1, model="test/model"
            ),
            final_call_tools=[_WRITE_TOOL],
        )

    assert model.tools_offered[-1] == ["write"]
    assert "`write`" in _user_texts(model.seen[-1])[-1]
    assert executed == ["look", "look", "write"]
    assert [tc["tool_name"] for tc in response.tool_calls_made] == [
        "look",
        "look",
        "write",
    ]
    assert len(model.seen) == 3  # no call after the final one
    assert response.hit_iteration_limit is True


@pytest.mark.asyncio
async def test_final_call_has_no_tools_by_default() -> None:
    model = _RecordingModel([["look"], ["look"]])
    await _run(model, max_tool_iterations=1)
    assert model.tools_offered[-1] is None


@pytest.mark.asyncio
async def test_final_call_tools_cannot_stream() -> None:
    from src.exceptions import ValidationException

    with pytest.raises(ValidationException):
        await _run(
            _ScriptedModel([]), stream_final=True, final_call_tools=[_WRITE_TOOL]
        )


class _WriteModel(_RecordingModel):
    """Writes on given turns; records which tools each call offered."""


def _empty_write_then(nudge: str | None):
    """A write_retry that asks for a round once a `write` call has been made."""
    asked: list[list[str]] = []

    def write_retry(calls: list[dict[str, Any]]) -> str | None:
        asked.append([c["tool_name"] for c in calls])
        return nudge if any(c["tool_name"] == "write" for c in calls) else None

    return write_retry, asked


async def _run_with_write(
    model: _ScriptedModel, *, max_tool_iterations: int, **kw: Any
) -> HonchoLLMCallResponse[Any]:
    async def executor(name: str, _input: dict[str, Any]) -> str:
        return "Not saved: held no entries" if name == "write" else "ok"

    with patch.object(tool_loop, "honcho_llm_call_inner", new=model):
        response = await execute_tool_loop(
            prompt="hi",
            max_tokens=64,
            messages=[{"role": "user", "content": "q"}],
            tools=[*_TOOLS, _WRITE_TOOL],
            tool_choice=None,
            tool_executor=executor,
            max_tool_iterations=max_tool_iterations,
            response_model=None,
            json_mode=False,
            temperature=None,
            stop_seqs=None,
            verbosity=None,
            enable_retry=False,
            retry_attempts=1,
            max_input_tokens=None,
            get_attempt_plan=_make_plan,
            before_retry_callback=lambda _r: None,
            retry_condition=llm_retry_condition(
                can_fall_back=False, retry_attempts=1, model="test/model"
            ),
            final_call_tools=[_WRITE_TOOL],
            **kw,
        )
    assert isinstance(response, HonchoLLMCallResponse)
    return response


@pytest.mark.asyncio
async def test_write_retry_after_the_final_call_shows_its_result_and_stops() -> None:
    """The final call's write saved nothing: the model sees that result and the
    nudge, gets one call with only the write tool, and the loop stops after it
    even though that write saved nothing too.
    """
    write_retry, asked = _empty_write_then("Try the write once more.")
    model = _WriteModel([["look"], ["look"], ["write"], ["write"], ["write"]])
    response = await _run_with_write(
        model, max_tool_iterations=2, write_retry=write_retry
    )

    assert len(model.seen) == 4  # 2 rounds, the final call, one retry
    assert len(asked) == 1  # asked once
    assert model.tools_offered[-1] == ["write"]
    last = model.seen[-1]
    assert last[-1] == UserMessage(content="Try the write once more.")
    # The final call's own result is replayed before the nudge.
    assert getattr(last[-2], "content", None) == "Not saved: held no entries"
    calls = response.tool_calls_made
    assert [c["tool_name"] for c in calls] == ["look", "look", "write", "write"]
    assert [bool(c.get("write_retry")) for c in calls] == [False, False, False, True]
    assert response.iterations == 4
    assert response.input_tokens == 40


@pytest.mark.asyncio
async def test_write_retry_after_the_model_stops_on_its_own() -> None:
    write_retry, asked = _empty_write_then("Try the write once more.")
    model = _WriteModel([["write"], [], ["write"], ["look"]])
    response = await _run_with_write(
        model, max_tool_iterations=5, write_retry=write_retry
    )

    assert len(model.seen) == 3
    assert len(asked) == 1
    assert model.tools_offered[-1] == ["write"]
    assert model.seen[-1][-1] == UserMessage(content="Try the write once more.")
    assert [c.get("write_retry", False) for c in response.tool_calls_made] == [
        False,
        True,
    ]
    assert response.hit_iteration_limit is False


@pytest.mark.asyncio
async def test_no_retry_round_when_write_retry_returns_none() -> None:
    write_retry, asked = _empty_write_then(None)
    model = _WriteModel([["look"], ["look"], ["write"]])
    await _run_with_write(model, max_tool_iterations=2, write_retry=write_retry)
    assert len(model.seen) == 3
    assert len(asked) == 1


@pytest.mark.asyncio
async def test_write_retry_needs_final_call_tools() -> None:
    from src.exceptions import ValidationException

    with pytest.raises(ValidationException):
        await _run(_ScriptedModel([]), write_retry=lambda _calls: "again")
