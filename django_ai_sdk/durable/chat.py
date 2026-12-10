from __future__ import annotations

import asyncio
import contextlib
from functools import partial
from typing import TYPE_CHECKING, Any

from asgiref.sync import sync_to_async
from dbos import DBOS, error
from django.http import HttpResponse, StreamingHttpResponse

from django_ai_sdk.agents.services import AgentService
from django_ai_sdk.durable import runtime, streams
from django_ai_sdk.events import CANCELLED, MessageEndEvent, StreamEndEvent
from django_ai_sdk.logger import get_logger
from django_ai_sdk.responses import events_sse, failure_sse, set_stream_headers
from django_ai_sdk.storage.base import StorageAdapterRegistry
from django_ai_sdk.tasks import aget_principal
from django_ai_sdk.utils import get_user_id, to_jsonable
from django_ai_sdk.views.schemas import Message

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

    from django.contrib.auth.base_user import AbstractBaseUser
    from django.contrib.auth.models import AnonymousUser
    from django.http import HttpResponseBase
    from durastream import AsyncBatchWriter, AsyncDurableStream, AsyncStore

    from django_ai_sdk.agents.base import Agent

logger = get_logger(__name__)

CHAT_WORKFLOW = "ai_sdk.chat_turn"
QUEUE = "chat"
STOP_CHECK_SECONDS = 0.25
LIVE_STATUSES = frozenset({"ENQUEUED", "PENDING", "DELAYED"})


class TurnInterrupted(Exception):
    pass


def get_workflow_id(stream_id: str) -> str:
    return f"chat-{stream_id}"


async def set_active_stream(thread_id: str, stream_id: str | None) -> None:
    for adapter_class in StorageAdapterRegistry.get_all_adapters():
        if await adapter_class.update_thread(
            thread_id, None, {streams.ACTIVE_STREAM_KEY: stream_id}
        ):
            return


async def clear_active_stream(thread_id: str, stream_id: str) -> None:
    for adapter_class in StorageAdapterRegistry.get_all_adapters():
        thread = await adapter_class.get_thread(thread_id)
        if thread is None:
            continue
        if thread.metadata.get(streams.ACTIVE_STREAM_KEY) == stream_id:
            await set_active_stream(thread_id, None)
        return


async def queue_permitted_turn(
    agent: Agent,
    protocol_messages: list[Any],
    thread_id: str,
    user: AbstractBaseUser | AnonymousUser | None,
) -> StreamingHttpResponse:
    stream_id = streams.generate_stream_id()
    if await sync_to_async(runtime.is_worker_missing)():
        logger.error("No ai_sdk_worker runs, so chat turn %s was not queued", stream_id)
        return durable_stream_response(
            agent, failure_sse(agent.protocol_handler, TurnInterrupted(stream_id))
        )
    await set_active_stream(thread_id, stream_id)
    await runtime.enqueue(
        CHAT_WORKFLOW,
        stream_id,
        thread_id,
        get_user_id(user),
        [to_jsonable(message) for message in protocol_messages],
        workflow_id=get_workflow_id(stream_id),
        queue=QUEUE,
    )
    return durable_stream_response(agent, follow_new_turn(agent, stream_id, thread_id))


async def follow_new_turn(agent: Agent, stream_id: str, thread_id: str) -> AsyncGenerator[bytes]:
    async with streams.open_store() as store:
        stream = await streams.wait_for_stream(store, stream_id, partial(is_turn_alive, stream_id))
        if stream is None:
            stream = await withdraw_turn(store, stream_id, thread_id)
        if stream is None:
            logger.warning("No worker started chat turn %s in time; it was withdrawn", stream_id)
            async for chunk in failure_sse(agent.protocol_handler, TurnInterrupted(stream_id)):
                yield chunk
            return
        async for chunk in follow_turn(agent, stream, 0, thread_id):
            yield chunk


async def withdraw_turn(
    store: AsyncStore, stream_id: str, thread_id: str
) -> AsyncDurableStream | None:
    """Cancel a turn no worker started in time, so it never answers after the client got an
    error. A worker that started it meanwhile wins: its stream is returned to follow.
    """
    with contextlib.suppress(error.DBOSNonExistentWorkflowError):
        await runtime.cancel(get_workflow_id(stream_id))
    if stream := await streams.open_stream(store, stream_id):
        return stream
    await clear_active_stream(thread_id, stream_id)
    return None


async def resume_turn(
    agent: Agent, stream_id: str, offset: int, thread_id: str | None = None
) -> HttpResponseBase:
    """204 only when the turn ended: a queued turn has no stream yet, but still answers."""
    if not await streams.has_stream(stream_id) and not await is_turn_alive(stream_id):
        return HttpResponse(status=204)
    return durable_stream_response(agent, follow_existing_turn(stream_id, offset, agent, thread_id))


async def follow_existing_turn(
    stream_id: str, offset: int, agent: Agent | None = None, thread_id: str | None = None
) -> AsyncGenerator[bytes]:
    async with streams.open_store() as store:
        stream = await streams.wait_for_stream(store, stream_id, partial(is_turn_alive, stream_id))
        if stream is not None:
            async for chunk in follow_turn(agent, stream, offset, thread_id):
                yield chunk


async def follow_turn(
    agent: Agent | None, stream: AsyncDurableStream, offset: int, thread_id: str | None
) -> AsyncGenerator[bytes]:
    """End with an error when the turn ended without closing its log: no worker writes it."""
    try:
        async for chunk in streams.follow(stream, offset, partial(is_turn_alive, stream.name)):
            yield chunk
    except streams.TurnAbandoned:
        logger.warning("Chat turn %s ended without closing its stream", stream.name)
        if thread_id is not None:
            await clear_active_stream(thread_id, stream.name)
        if agent is not None:
            async for chunk in failure_sse(agent.protocol_handler, TurnInterrupted(stream.name)):
                yield chunk


def durable_stream_response(agent: Agent, chunks: AsyncGenerator[bytes]) -> StreamingHttpResponse:
    response = StreamingHttpResponse(chunks, content_type=streams.CONTENT_TYPE)
    return set_stream_headers(response, agent.protocol_handler)


async def is_turn_alive(stream_id: str) -> bool:
    """Whether the turn is queued or running; a turn DBOS does not know is not."""
    try:
        status = await runtime.status(get_workflow_id(stream_id))
    except error.DBOSNonExistentWorkflowError:
        return False
    return status is not None and status.status in LIVE_STATUSES


@DBOS.workflow(name=CHAT_WORKFLOW)
async def run_chat_turn(
    stream_id: str, thread_id: str, user_id: str | None, messages: list[Any]
) -> None:
    await DBOS.run_step_async(
        {"name": "chat_turn"}, write_turn_stream, stream_id, thread_id, user_id, messages
    )


async def open_or_create(store: AsyncStore, stream_id: str) -> tuple[AsyncDurableStream, bool]:
    if stream := await streams.open_stream(store, stream_id):
        return stream, True
    return await store.create(stream_id, streams.CONTENT_TYPE), False


async def write_turn_stream(
    stream_id: str, thread_id: str, user_id: str | None, messages: list[Any]
) -> None:
    async with runtime.fresh_connections():
        await streams.delete_finished_streams()
        async with streams.open_store() as store:
            stream, left_by_dead_worker = await open_or_create(store, stream_id)
            if not stream.writable:
                logger.warning("Durable stream %s is written by another worker", stream_id)
                return
            try:
                if not stream.closed:
                    await write_turn(stream, thread_id, user_id, messages, left_by_dead_worker)
            finally:
                if not stream.closed:
                    await stream.close()
                try:
                    await clear_active_stream(thread_id, stream_id)
                except Exception:
                    logger.exception("Could not clear the active stream of thread %s", thread_id)
                await streams.clear_stop(stream_id)


async def write_turn(
    stream: AsyncDurableStream,
    thread_id: str,
    user_id: str | None,
    messages: list[Any],
    left_by_dead_worker: bool,
) -> None:
    from durastream import AsyncBatchWriter

    user = await aget_principal(user_id, source="durable chat") if user_id else None
    agent = await AgentService.get_agent(thread_id, user=user)
    async with AsyncBatchWriter(stream) as writer:
        if left_by_dead_worker:
            logger.warning("Chat turn %s was cut off by a stopped worker", stream.name)
            await write_failure(writer, agent, TurnInterrupted(stream.name))
            return
        reply = asyncio.ensure_future(copy_reply(writer, agent, thread_id, user, messages))
        while not reply.done():
            await asyncio.wait({reply}, timeout=STOP_CHECK_SECONDS)
            if not reply.done() and streams.is_stop_requested(stream.name):
                reply.cancel()
                await asyncio.wait({reply})
                await write_cancelled(writer, agent)
                return
        if (exc := reply.exception()) is not None:
            logger.error("Chat turn %s failed", stream.name, exc_info=exc)
            await write_failure(writer, agent, exc)


async def copy_reply(
    writer: AsyncBatchWriter,
    agent: Agent,
    thread_id: str,
    user: AbstractBaseUser | None,
    messages: list[Any],
) -> None:
    token = streams.running_on_worker.set(True)
    try:
        response = await agent.as_view(
            [Message.model_validate(m) for m in messages], thread_id=thread_id, user=user
        )
    finally:
        streams.running_on_worker.reset(token)
    async for chunk in response.streaming_content:
        writer.write(chunk)


async def write_failure(writer: AsyncBatchWriter, agent: Agent, exc: BaseException) -> None:
    async for chunk in failure_sse(agent.protocol_handler, exc):
        writer.write(chunk)


async def write_cancelled(writer: AsyncBatchWriter, agent: Agent) -> None:
    ending = [MessageEndEvent(finish_reason=CANCELLED), StreamEndEvent()]
    async for chunk in events_sse(agent.protocol_handler, ending):
        writer.write(chunk)


__all__ = [
    "CHAT_WORKFLOW",
    "QUEUE",
    "clear_active_stream",
    "follow_existing_turn",
    "follow_new_turn",
    "follow_turn",
    "queue_permitted_turn",
    "resume_turn",
    "set_active_stream",
    "TurnInterrupted",
    "write_turn",
    "write_turn_stream",
]
