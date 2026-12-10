from __future__ import annotations

import asyncio
import contextvars
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING

from django_ai_sdk.logger import get_logger
from django_ai_sdk.utils import resolve_setting

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Awaitable, Callable

    from durastream import AsyncDurableStream, AsyncStore

logger = get_logger(__name__)

ACTIVE_STREAM_KEY = "active_stream_id"
CONTENT_TYPE = "text/event-stream"
KEEP_CLOSED_SECONDS = 60
START_TIMEOUT_SECONDS = 120
OPEN_RETRY_SECONDS = 0.05
TURN_CHECK_SECONDS = 1.0


class TurnAbandoned(Exception):
    """The turn ended while its log stayed open: nothing writes to it any more."""


running_on_worker: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "running_on_worker", default=False
)


def is_enabled() -> bool:
    return bool(resolve_setting("AI_SDK_DURABLE_STREAMS", False))


def should_queue_turn(thread_id: str | None) -> bool:
    return bool(thread_id) and is_enabled() and not running_on_worker.get()


def get_root() -> Path:
    return Path(resolve_setting("AI_SDK_DURABLE_STREAMS_PATH", ""))


def generate_stream_id() -> str:
    return f"turn-{uuid.uuid4().hex}"


@asynccontextmanager
async def open_store() -> AsyncGenerator[AsyncStore]:
    """A store of its own: durastream keeps every handle it opened until the store closes."""
    from durastream import AsyncStore

    store = await asyncio.to_thread(AsyncStore, str(get_root()))
    try:
        yield store
    finally:
        await store.close()


def get_stop_marker(stream_id: str) -> Path:
    return get_root() / "stop" / stream_id


def create_stop_marker(stream_id: str) -> None:
    marker = get_stop_marker(stream_id)
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.touch()


async def request_stop(stream_id: str) -> None:
    await asyncio.to_thread(create_stop_marker, stream_id)


def is_stop_requested(stream_id: str) -> bool:
    return get_stop_marker(stream_id).exists()


async def clear_stop(stream_id: str) -> None:
    await asyncio.to_thread(get_stop_marker(stream_id).unlink, missing_ok=True)


def with_event_id(offset: int, record: bytes) -> bytes:
    return f"id: {offset}\n".encode() + record


async def open_stream(store: AsyncStore, stream_id: str) -> AsyncDurableStream | None:
    try:
        return await store.open(stream_id)
    except KeyError:
        return None


async def wait_for_stream(
    store: AsyncStore, stream_id: str, is_turn_alive: Callable[[], Awaitable[bool]]
) -> AsyncDurableStream | None:
    give_up_at = time.monotonic() + START_TIMEOUT_SECONDS
    next_check_at = time.monotonic() + TURN_CHECK_SECONDS
    while time.monotonic() < give_up_at:
        if stream := await open_stream(store, stream_id):
            return stream
        if time.monotonic() >= next_check_at:
            next_check_at = time.monotonic() + TURN_CHECK_SECONDS
            if not await is_turn_alive():
                return None
        await asyncio.sleep(OPEN_RETRY_SECONDS)
    return None


async def follow(
    stream: AsyncDurableStream,
    offset: int = 0,
    is_turn_alive: Callable[[], Awaitable[bool]] | None = None,
) -> AsyncGenerator[bytes]:
    """Raises TurnAbandoned when the turn ended but its log stays open."""
    position = max(offset, 0)
    records = stream.subscribe(position)
    try:
        while True:
            try:
                record = await read_next_record(stream, records, position, is_turn_alive)
            except StopAsyncIteration:
                return
            yield with_event_id(position, record)
            position += 1
    finally:
        await records.aclose()


async def read_next_record(
    stream: AsyncDurableStream,
    records: AsyncGenerator[bytes],
    position: int,
    is_turn_alive: Callable[[], Awaitable[bool]] | None,
) -> bytes:
    next_record = asyncio.ensure_future(anext(records))
    try:
        while not next_record.done():
            await asyncio.wait({next_record}, timeout=TURN_CHECK_SECONDS)
            if not next_record.done() and await is_abandoned(stream, position, is_turn_alive):
                raise TurnAbandoned(stream.name)
        return next_record.result()
    finally:
        if not next_record.done():
            next_record.cancel()
            await asyncio.wait({next_record})


async def is_abandoned(
    stream: AsyncDurableStream,
    position: int,
    is_turn_alive: Callable[[], Awaitable[bool]] | None,
) -> bool:
    if is_turn_alive is None or await is_turn_alive():
        return False
    await stream.refresh()
    return not stream.closed and stream.next_offset <= position


async def has_stream(stream_id: str) -> bool:
    async with open_store() as store:
        return await open_stream(store, stream_id) is not None


def is_finished_before(log: Path, keep_after: float) -> bool:
    try:
        return log.stat().st_mtime < keep_after
    except FileNotFoundError:
        return True


async def delete_finished_streams() -> int:
    from durastream import DurastreamError

    if not get_root().is_dir():
        return 0
    deleted = 0
    keep_after = time.time() - KEEP_CLOSED_SECONDS
    async with open_store() as store:
        for name in await store.list():
            log = get_root() / "streams" / f"{name}.log"
            if not await asyncio.to_thread(is_finished_before, log, keep_after):
                continue
            try:
                stream = await store.open(name)
                if not stream.closed:
                    continue
                await store.delete(name)
            except (DurastreamError, KeyError, OSError):
                logger.warning("Could not delete durable stream %s", name, exc_info=True)
                continue
            await clear_stop(name)
            deleted += 1
    return deleted


__all__ = [
    "ACTIVE_STREAM_KEY",
    "CONTENT_TYPE",
    "clear_stop",
    "create_stop_marker",
    "delete_finished_streams",
    "follow",
    "generate_stream_id",
    "get_root",
    "get_stop_marker",
    "has_stream",
    "is_abandoned",
    "is_enabled",
    "is_finished_before",
    "is_stop_requested",
    "open_store",
    "open_stream",
    "read_next_record",
    "request_stop",
    "running_on_worker",
    "should_queue_turn",
    "TurnAbandoned",
    "wait_for_stream",
    "with_event_id",
]
