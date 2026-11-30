import json
from unittest import mock

import pytest
from openai.lib.streaming.chat import ChatCompletionStreamState
from openai.types.chat import ChatCompletionChunk
from pydantic import ValidationError

from django_ai_sdk.events import (
    MessageEndEvent,
    MessageStartEvent,
    StreamEndEvent,
    TextChunkEvent,
    ToolCallStartEvent,
    ToolInputCompleteEvent,
)
from django_ai_sdk.protocols.openai import OpenAIProtocolHandler

# The SSE body the handler sent before it built chunks from the openai types.
SSE_BEFORE_OPENAI_TYPES = (
    'data: {"id": "chatcmpl-000000000000000000000000", "object": "chat.completion.chunk", "created": 1700000000, "model": "gpt-test", "choices": [{"index": 0, "delta": {"role": "assistant", "content": null, "tool_calls": null}, "finish_reason": null}]}\n\n'
    'data: {"id": "chatcmpl-000000000000000000000000", "object": "chat.completion.chunk", "created": 1700000000, "model": "gpt-test", "choices": [{"index": 0, "delta": {"role": null, "content": "Looking ", "tool_calls": null}, "finish_reason": null}]}\n\n'
    'data: {"id": "chatcmpl-000000000000000000000000", "object": "chat.completion.chunk", "created": 1700000000, "model": "gpt-test", "choices": [{"index": 0, "delta": {"role": null, "content": "it up.", "tool_calls": null}, "finish_reason": null}]}\n\n'
    'data: {"id": "chatcmpl-000000000000000000000000", "object": "chat.completion.chunk", "created": 1700000000, "model": "gpt-test", "choices": [{"index": 0, "delta": {"role": null, "content": null, "tool_calls": [{"id": "call-1", "type": "function", "function": {"name": "search", "arguments": "{\\"q\\": \\"x\\"}"}}, {"id": "call-2", "type": "function", "function": {"name": "lookup", "arguments": "{\\"id\\": 7}"}}]}, "finish_reason": "tool_calls"}]}\n\n'
    "data: [DONE]\n\n"
)


class Scripted:
    def __init__(self, *events):
        self.events = events

    async def stream(self, messages):
        for event in self.events:
            yield event


def text_then_two_tool_calls():
    return Scripted(
        MessageStartEvent(message_id="m1"),
        TextChunkEvent(content="Looking "),
        TextChunkEvent(content="it up."),
        ToolCallStartEvent(tool_call_id="call-1", tool_name="search"),
        ToolInputCompleteEvent(tool_call_id="call-1", tool_name="search", tool_input={"q": "x"}),
        ToolCallStartEvent(tool_call_id="call-2", tool_name="lookup"),
        ToolInputCompleteEvent(tool_call_id="call-2", tool_name="lookup", tool_input={"id": 7}),
        MessageEndEvent(finish_reason="tool_calls"),
        StreamEndEvent(),
    )


def chunk_payloads(sse_body):
    frames = [frame.removeprefix("data: ") for frame in sse_body.split("\n\n") if frame]
    assert frames[-1] == "[DONE]"
    return [json.loads(frame) for frame in frames[:-1]]


async def stream_body():
    with (
        mock.patch("django_ai_sdk.protocols.openai.time.time", return_value=1700000000),
        mock.patch("django_ai_sdk.protocols.openai.uuid.uuid4") as uuid4,
    ):
        uuid4.return_value.hex = "0" * 32
        handler = OpenAIProtocolHandler(model="gpt-test")
        return b"".join([frame async for frame in handler.sse(text_then_two_tool_calls(), [])])


@pytest.mark.asyncio
async def test_the_stream_only_gains_the_tool_call_index():
    after = chunk_payloads((await stream_body()).decode())

    tool_calls = after[-1]["choices"][0]["delta"]["tool_calls"]
    assert [call.pop("index") for call in tool_calls] == [0, 1]
    assert after == chunk_payloads(SSE_BEFORE_OPENAI_TYPES)


def test_the_stream_before_openai_types_was_not_a_valid_chunk():
    final = chunk_payloads(SSE_BEFORE_OPENAI_TYPES)[-1]

    with pytest.raises(ValidationError, match="index"):
        ChatCompletionChunk.model_validate(final)


@pytest.mark.asyncio
async def test_openai_stream_state_reads_the_stream():
    state = ChatCompletionStreamState()
    for payload in chunk_payloads((await stream_body()).decode()):
        list(state.handle_chunk(ChatCompletionChunk.model_validate(payload)))

    [choice] = state.get_final_completion().choices
    assert choice.finish_reason == "tool_calls"
    assert choice.message.content == "Looking it up."
    assert [
        (call.id, call.function.name, json.loads(call.function.arguments))
        for call in choice.message.tool_calls or []
    ] == [("call-1", "search", {"q": "x"}), ("call-2", "lookup", {"id": 7})]


async def final_choice(*events):
    body = b"".join([frame async for frame in OpenAIProtocolHandler().sse(Scripted(*events), [])])
    return chunk_payloads(body.decode())[-1]["choices"][0]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("event_reason", "openai_reason"),
    [("content-filter", "content_filter"), ("error", "stop"), ("other", "stop"), (None, "stop")],
)
async def test_the_finish_reason_is_always_one_openai_knows(event_reason, openai_reason):
    choice = await final_choice(MessageEndEvent(finish_reason=event_reason), StreamEndEvent())

    assert choice["finish_reason"] == openai_reason


@pytest.mark.asyncio
async def test_a_repeated_tool_call_id_keeps_both_calls_in_order():
    choice = await final_choice(
        ToolCallStartEvent(tool_call_id="call-1", tool_name="search"),
        ToolInputCompleteEvent(tool_call_id="call-1", tool_name="search", tool_input={"q": "a"}),
        ToolCallStartEvent(tool_call_id="call-1", tool_name="search"),
        ToolInputCompleteEvent(tool_call_id="call-1", tool_name="search", tool_input={"q": "b"}),
        MessageEndEvent(finish_reason="tool_calls"),
        StreamEndEvent(),
    )

    calls = choice["delta"]["tool_calls"]
    assert [(call["index"], call["function"]["arguments"]) for call in calls] == [
        (0, '{"q": "a"}'),
        (1, '{"q": "b"}'),
    ]
