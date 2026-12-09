from __future__ import annotations

import uuid
from contextlib import aclosing
from typing import TYPE_CHECKING, Any, cast

from django.http import StreamingHttpResponse

from django_ai_sdk.adapters.base import get_error_chunk, get_error_event
from django_ai_sdk.common import StreamWriter
from django_ai_sdk.errors import describe_error
from django_ai_sdk.events import MessageStartEvent, StreamEndEvent
from django_ai_sdk.logger import get_logger
from django_ai_sdk.protocols.utils import format_sse
from django_ai_sdk.utils import resolve_setting

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Callable, Coroutine, Sequence

    from django_ai_sdk.adapters.interfaces import Streamable
    from django_ai_sdk.adapters.suggestions import SuggestionGenerator
    from django_ai_sdk.common import ChatMessage
    from django_ai_sdk.events import StreamEvent
    from django_ai_sdk.protocols.base import BaseProtocolHandler
    from django_ai_sdk.storage.base import BaseStorageAdapter

logger = get_logger(__name__)


class FixedEvents:
    model: str | None = None
    instructions: str | None = None
    suggestion_generator: SuggestionGenerator | None = None

    def __init__(self, events: Sequence[StreamEvent]) -> None:
        self.events = list(events)

    async def stream(self, messages: list[ChatMessage]) -> AsyncGenerator[StreamEvent, None]:
        for event in self.events:
            yield event


class FailedStream(FixedEvents):
    def __init__(self, event: StreamEvent, message_id: str) -> None:
        super().__init__([MessageStartEvent(message_id=message_id), event, StreamEndEvent()])


def events_sse(
    protocol_handler: BaseProtocolHandler, events: Sequence[StreamEvent]
) -> AsyncGenerator[bytes, None]:
    return protocol_handler.sse(FixedEvents(events), [])


def failure_sse(
    protocol_handler: BaseProtocolHandler, exc: BaseException
) -> AsyncGenerator[bytes, None]:
    return events_sse(
        protocol_handler,
        [
            MessageStartEvent(message_id=str(uuid.uuid4())),
            get_error_event(describe_error(exc)),
            StreamEndEvent(),
        ],
    )


def set_stream_headers(
    response: StreamingHttpResponse,
    protocol_handler: BaseProtocolHandler,
    extra_headers: dict[str, str] | None = None,
) -> StreamingHttpResponse:
    response["Cache-Control"] = "no-cache"
    cors_origin = resolve_setting("AI_SDK_STREAM_CORS_ORIGIN")
    if cors_origin:
        response["Access-Control-Allow-Origin"] = cors_origin
    response["Access-Control-Allow-Headers"] = "Cache-Control"
    for key, value in {**protocol_handler.response_headers, **(extra_headers or {})}.items():
        response[key] = value
    return response


async def _ensure_adapter(
    adapter: Streamable | Callable[[], Coroutine[None, None, Streamable]],
    messages: list[ChatMessage],
    protocol_handler: BaseProtocolHandler,
    storage_adapter: BaseStorageAdapter | None = None,
    warmup: AsyncGenerator[dict[str, Any], None] | None = None,
) -> AsyncGenerator[bytes, None]:
    yield format_sse({"type": "data-warmup", "data": {"status": "start"}, "transient": True})

    try:
        if warmup is not None:
            async with aclosing(warmup) as parts:
                async for part in parts:
                    yield format_sse(part)
        if callable(adapter):
            factory = cast("Callable[[], Coroutine[None, None, Streamable]]", adapter)
            adapter = await factory()
    except Exception as exc:
        info = describe_error(exc)
        logger.error(
            "Adapter initialization failed [%s] %s: %s: %s",
            info.ref,
            info.code,
            type(exc).__name__,
            exc,
            exc_info=exc,
        )
        message_id = str(uuid.uuid4())
        if storage_adapter:
            writer = StreamWriter(
                message_id=message_id, storage_callback=storage_adapter.storage_callback
            )
            writer.add_chunk(get_error_chunk(exc, info))
            await writer.finalize("error")
        yield format_sse({"type": "data-warmup", "data": {"status": "failed"}, "transient": True})
        async for chunk in protocol_handler.sse(
            FailedStream(get_error_event(info), message_id), messages
        ):
            yield chunk
        return

    yield format_sse({"type": "data-warmup", "data": {"status": "ready"}, "transient": True})
    async for chunk in protocol_handler.sse(adapter, messages):
        yield chunk


async def stream_response(
    adapter: Streamable | Callable[[], Coroutine[None, None, Streamable]],
    messages: list[ChatMessage],
    protocol_handler: BaseProtocolHandler,
    extra_headers: dict[str, str] | None = None,
    storage_adapter: BaseStorageAdapter | None = None,
    warmup: AsyncGenerator[dict[str, Any], None] | None = None,
) -> StreamingHttpResponse:
    """storage_adapter: Stores an errored reply if the adapter factory itself fails
    warmup: Parts to stream, as they arrive, before the adapter factory runs"""
    logger.debug(
        f"Stream response initiated: adapter={type(adapter).__name__ if not callable(adapter) else 'factory'}, messages={len(messages)}, protocol={type(protocol_handler).__name__}"
    )

    sse_stream = _ensure_adapter(adapter, messages, protocol_handler, storage_adapter, warmup)

    response = StreamingHttpResponse(sse_stream, content_type="text/event-stream")
    set_stream_headers(response, protocol_handler, extra_headers)
    logger.debug("Stream response configured and ready")
    return response
