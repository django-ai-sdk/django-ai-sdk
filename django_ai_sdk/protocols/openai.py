from __future__ import annotations

import copy
import json
import time
import uuid
from typing import TYPE_CHECKING, Any, Literal, cast, get_args

from openai.types.chat.chat_completion_chunk import (
    ChatCompletionChunk,
    Choice,
    ChoiceDelta,
    ChoiceDeltaToolCall,
    ChoiceDeltaToolCallFunction,
)

from django_ai_sdk.common import ChatMessage
from django_ai_sdk.errors import get_error_spec
from django_ai_sdk.protocols.base import BaseProtocolHandler
from django_ai_sdk.protocols.utils import format_sse

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

    from django_ai_sdk.adapters.interfaces import Streamable
    from django_ai_sdk.events import (
        ErrorEvent,
        MessageEndEvent,
        TextChunkEvent,
        ToolCallStartEvent,
        ToolInputCompleteEvent,
    )

FinishReason = Literal["stop", "length", "tool_calls", "content_filter", "function_call"]


def to_openai_finish_reason(finish_reason: str | None) -> FinishReason:
    # Events use "content-filter" (Vercel). OpenAI uses "content_filter".
    # A reason OpenAI does not know becomes "stop" rather than failing the stream.
    openai_reason = (finish_reason or "stop").replace("-", "_")
    for known in get_args(FinishReason):
        if openai_reason == known:
            return known
    return "stop"


class OpenAIProtocolHandler(BaseProtocolHandler):
    def __init__(self, model: str = "gpt-4") -> None:
        self.model = model
        self.id: str | None = None
        self.text_buffer: str = ""
        self.tool_calls_buffer: list[ChoiceDeltaToolCall] = []
        self.current_tool_call: ToolCallStartEvent | None = None

    def to_chat_messages(
        self,
        protocol_messages: list[Any],
    ) -> list[ChatMessage]:
        messages = []
        for msg in protocol_messages:
            if isinstance(msg, dict) and "role" in msg and "content" in msg:
                messages.append(
                    ChatMessage(
                        role=msg["role"],
                        content=msg["content"],
                    )
                )
        return messages

    def from_chat_messages(self, chat_messages: list[ChatMessage]) -> list[dict]:
        return [{"role": msg.role, "content": msg.content} for msg in chat_messages]

    def _chunk_frame(
        self,
        *,
        role: Literal["assistant"] | None = None,
        content: str | None = None,
        tool_calls: list[ChoiceDeltaToolCall] | None = None,
        finish_reason: FinishReason | None = None,
    ) -> bytes:
        chunk = ChatCompletionChunk(
            id=self.id or f"chatcmpl-{uuid.uuid4().hex[:24]}",
            object="chat.completion.chunk",
            created=int(time.time()),
            model=self.model,
            choices=[
                Choice(
                    index=0,
                    delta=ChoiceDelta(role=role, content=content, tool_calls=tool_calls),
                    finish_reason=finish_reason,
                )
            ],
        )
        # Unset optional fields stay off the wire, so the chunk keeps its pre-openai-types shape.
        return format_sse(chunk.model_dump(exclude_unset=True))

    async def sse(
        self,
        adapter: Streamable,
        messages: list[ChatMessage],
    ) -> AsyncGenerator[bytes, None]:
        state = copy.copy(self)
        state.id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        state.tool_calls_buffer = []
        state.current_tool_call = None

        yield state._chunk_frame(role="assistant")

        events = adapter.stream(messages)

        try:
            async for event in events:
                match event.event_type:
                    case "message_start":
                        pass

                    case "text_chunk":
                        text_event = cast("TextChunkEvent", event)
                        yield state._chunk_frame(content=text_event.content)

                    case "reasoning_chunk":
                        pass

                    case "tool_call_start":
                        tool_start = cast("ToolCallStartEvent", event)
                        state.current_tool_call = tool_start

                    case "tool_input_complete":
                        tool_input = cast("ToolInputCompleteEvent", event)
                        args = (
                            json.dumps(tool_input.tool_input)
                            if isinstance(tool_input.tool_input, dict)
                            else str(tool_input.tool_input)
                        )
                        if state.current_tool_call:
                            state.tool_calls_buffer.append(
                                ChoiceDeltaToolCall(
                                    index=len(state.tool_calls_buffer),
                                    id=state.current_tool_call.tool_call_id,
                                    type="function",
                                    function=ChoiceDeltaToolCallFunction(
                                        name=state.current_tool_call.tool_name,
                                        arguments=args,
                                    ),
                                )
                            )
                            state.current_tool_call = None
                        else:
                            for call in state.tool_calls_buffer:
                                if call.id == tool_input.tool_call_id and call.function:
                                    call.function.arguments = args

                    case "tool_output":
                        pass

                    case "data":
                        pass

                    case "message_end":
                        end_event = cast("MessageEndEvent", event)
                        yield state._chunk_frame(
                            tool_calls=state.tool_calls_buffer or None,
                            finish_reason=to_openai_finish_reason(end_event.finish_reason),
                        )

                    case "error":
                        error_event = cast("ErrorEvent", event)
                        spec = get_error_spec(error_event.error_code)
                        yield format_sse(
                            {
                                "error": {
                                    "message": str(spec.message),
                                    "type": "server_error",
                                    "code": spec.code,
                                    "retryable": spec.retryable,
                                    "ref": error_event.ref,
                                }
                            }
                        )

                    case "stream_end":
                        yield format_sse("[DONE]")

        finally:
            pass
