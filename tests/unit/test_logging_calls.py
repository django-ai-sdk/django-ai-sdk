"""Stdlib logging formats with `%s` args and takes tracebacks via `exc_info`."""

import asyncio
import logging

import pytest


@pytest.mark.asyncio
async def test_a_failed_trace_write_logs_its_traceback(caplog):
    from django_ai_sdk.tracing.context import _log_write_failure

    async def boom():
        raise RuntimeError("db down")

    task = asyncio.ensure_future(boom())
    await asyncio.gather(task, return_exceptions=True)

    with caplog.at_level(logging.DEBUG, logger="django_ai_sdk"):
        _log_write_failure(task)

    [record] = caplog.records
    assert record.getMessage() == "Trace write failed: db down"
    assert "Traceback" in caplog.text and "RuntimeError: db down" in caplog.text


@pytest.mark.django_db
@pytest.mark.asyncio
async def test_a_failed_agent_lookup_names_the_agent(caplog):
    from django_ai_sdk.agents.services import AgentService

    with caplog.at_level(logging.DEBUG, logger="django_ai_sdk"), pytest.raises(ValueError):
        await AgentService.get("no-such-agent")

    assert any("RuntimeAgent lookup failed for no-such-agent:" in r.getMessage() for r in caplog.records)


def test_tool_call_arguments_stay_out_of_the_info_log(caplog):
    from unittest.mock import MagicMock

    from haystack.dataclasses import ChatMessage, ToolCall

    from django_ai_sdk.agents.tool_agent import LogToolCallsHook

    call = ToolCall(tool_name="send_email", arguments={"to": "a@b.c", "token": "s3cret"})
    state = MagicMock(data={"messages": [ChatMessage.from_assistant(tool_calls=[call])]})
    with caplog.at_level(logging.DEBUG, logger="django_ai_sdk"):
        LogToolCallsHook().run(state)

    info = [r.getMessage() for r in caplog.records if r.levelno == logging.INFO]
    debug = [r.getMessage() for r in caplog.records if r.levelno == logging.DEBUG]
    assert info == ["Tool call: send_email"]
    assert any("s3cret" in msg for msg in debug)
