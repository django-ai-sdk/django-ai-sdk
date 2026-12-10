from __future__ import annotations

import asyncio
import json
import os
import threading
import time

import pytest
from django.http import StreamingHttpResponse
from django_ai_sdk import Agent
from django_ai_sdk.agents.services import AgentService
from django_ai_sdk.checks import can_lock_files
from django_ai_sdk.durable import runtime, streams
from django_ai_sdk.permissions import AllowAll
from django_ai_sdk.protocols.utils import format_sse
from django_ai_sdk.views.schemas import Message


# Without flock (Windows) a reader never sees another store's appends: it waits forever.
needs_flock = pytest.mark.skipif(not can_lock_files(), reason="durable streams need flock")


def is_postgres() -> bool:
    from django.db import connection

    return connection.vendor == "postgresql"


class StreamAgent(Agent):
    _skip_auto_register = True
    permissions = [AllowAll]
    name = "stream-agent"
    title_generation = False


class ScriptedTurn:
    def __init__(self, parts: list[str], pause_at: int | None = None) -> None:
        self.parts = parts
        self.pause_at = pause_at
        self.release = threading.Event()
        self.calls = 0
        self.cancelled = threading.Event()

    async def chunks(self):
        self.calls += 1
        try:
            for i, part in enumerate(self.parts):
                if i == self.pause_at:
                    while not self.release.is_set():
                        await asyncio.sleep(0.02)
                yield format_sse({"type": "text-delta", "id": "t", "delta": part})
            yield format_sse("[DONE]")
        except asyncio.CancelledError:
            self.cancelled.set()
            raise


@pytest.fixture
def durable_chat(dbos, settings, tmp_path, monkeypatch):
    settings.AI_SDK_DURABLE_STREAMS = True
    settings.AI_SDK_DURABLE_STREAMS_PATH = str(tmp_path / "streams")
    agent = StreamAgent()

    async def get_agent(thread_id, user=None):
        return agent

    monkeypatch.setattr(AgentService, "get_agent", get_agent)
    monkeypatch.setattr(runtime, "is_worker_missing", lambda: False)
    return agent


def use_turn(monkeypatch, turn: Turn) -> None:
    async def chat_turn(agent, messages, thread, thread_id, storage_adapter, user):
        return StreamingHttpResponse(turn.chunks(), content_type="text/event-stream")

    monkeypatch.setattr("django_ai_sdk.agents.chat.chat_turn", chat_turn)


@pytest.fixture
def user(django_user_model):
    return django_user_model.objects.create_user(email="durable@example.com")


async def a_thread(user):
    from django_ai_sdk.conversation.models import Thread

    return str((await Thread.objects.acreate(user=user)).id)


def ask(text: str = "hi") -> list[Message]:
    return [Message.model_validate({"role": "user", "parts": [{"type": "text", "text": text}]})]


def events(body: bytes) -> list[tuple[int | None, str]]:
    found = []
    for block in body.decode().split("\n\n"):
        if not block.strip():
            continue
        event_id, data = None, ""
        for line in block.splitlines():
            if line.startswith("id: "):
                event_id = int(line.removeprefix("id: "))
            elif line.startswith("data: "):
                data = line.removeprefix("data: ")
        found.append((event_id, data))
    return found


def deltas(found: list[tuple[int | None, str]]) -> str:
    return "".join(json.loads(data).get("delta", "") for _, data in found if data.startswith("{"))


async def read_all(response) -> bytes:
    return b"".join([chunk async for chunk in response.streaming_content])


async def active_stream(thread_id: str) -> str | None:
    from django_ai_sdk.conversation.models import Thread

    thread = await Thread.objects.aget(id=thread_id)
    return (thread.metadata or {}).get(streams.ACTIVE_STREAM_KEY)


async def until(check, seconds: float = 10) -> None:
    give_up_at = time.monotonic() + seconds
    while time.monotonic() < give_up_at:
        if await check():
            return
        await asyncio.sleep(0.05)
    raise AssertionError("condition not met in time")


@needs_flock
@pytest.mark.django_db(transaction=True)
class TestDurableChat:
    async def test_the_turn_runs_on_the_worker_and_every_event_carries_its_offset(
        self, durable_chat, user, monkeypatch
    ):
        turn = ScriptedTurn(["Hel", "lo"])
        use_turn(monkeypatch, turn)
        thread_id = await a_thread(user)

        response = await durable_chat.as_view(ask(), thread_id=thread_id, user=user)
        found = events(await read_all(response))

        assert deltas(found) == "Hello"
        assert [event_id for event_id, _ in found] == [0, 1, 2]
        assert found[-1][1] == "[DONE]"
        assert turn.calls == 1
        await until(lambda: is_none(active_stream(thread_id)))

    async def test_a_client_that_left_continues_from_its_offset(
        self, durable_chat, user, monkeypatch
    ):
        turn = ScriptedTurn(["one ", "two ", "three"], pause_at=1)
        use_turn(monkeypatch, turn)
        thread_id = await a_thread(user)

        response = await durable_chat.as_view(ask(), thread_id=thread_id, user=user)
        chunks = response.streaming_content
        first = await anext(chunks)
        await chunks.aclose()
        assert [event_id for event_id, _ in events(first)] == [0]

        turn.release.set()
        resumed = await durable_chat.resume_view(thread_id, 1, user=user)
        found = events(await read_all(resumed))

        assert [event_id for event_id, _ in found] == [1, 2, 3]
        assert deltas(found) == "two three"
        assert not turn.cancelled.is_set()

    async def test_stop_cancels_the_turn_and_ends_the_stream(self, durable_chat, user, monkeypatch):
        turn = ScriptedTurn(["kept", "never"], pause_at=1)
        use_turn(monkeypatch, turn)
        thread_id = await a_thread(user)

        response = await durable_chat.as_view(ask(), thread_id=thread_id, user=user)
        chunks = response.streaming_content
        first = await anext(chunks)
        assert await durable_chat.stop_turn(thread_id, user=user) is True
        rest = b"".join([chunk async for chunk in chunks])

        assert turn.cancelled.wait(5)
        found = events(first + rest)
        assert deltas(found) == "kept"
        assert any(data.replace(" ", "") == '{"type":"abort"}' for _, data in found)
        assert not any("finishReason" in data for _, data in found)
        await until(lambda: is_none(active_stream(thread_id)))
        assert await durable_chat.stop_turn(thread_id, user=user) is False

    async def test_resume_without_a_running_turn_is_204(self, durable_chat, user):
        thread_id = await a_thread(user)

        response = await durable_chat.resume_view(thread_id, 0, user=user)

        assert response.status_code == 204

    async def test_a_turn_no_worker_starts_in_time_is_withdrawn(self, durable_chat, user, monkeypatch):
        from django_ai_sdk.durable import chat, runtime

        cancelled = []

        async def enqueue(*args, **kwargs):
            return kwargs["workflow_id"]

        async def cancel(workflow_id):
            cancelled.append(workflow_id)

        async def still_queued(stream_id):
            return True

        monkeypatch.setattr(runtime, "enqueue", enqueue)
        monkeypatch.setattr(runtime, "cancel", cancel)
        monkeypatch.setattr(chat, "is_turn_alive", still_queued)
        monkeypatch.setattr(streams, "START_TIMEOUT_SECONDS", 0.3)
        thread_id = await a_thread(user)

        response = await durable_chat.as_view(ask(), thread_id=thread_id, user=user)
        stream_id = await active_stream(thread_id)
        found = events(await read_all(response))

        assert cancelled == [chat.get_workflow_id(stream_id)]
        assert await active_stream(thread_id) is None
        assert any('"type":"error"' in data.replace(" ", "") for _, data in found)

    async def test_resume_of_a_queued_turn_follows_it_instead_of_204(self, durable_chat, monkeypatch):
        from django_ai_sdk.durable import chat

        async def still_queued(stream_id):
            return True

        monkeypatch.setattr(chat, "is_turn_alive", still_queued)
        monkeypatch.setattr(streams, "START_TIMEOUT_SECONDS", 0.3)

        response = await resume(durable_chat, streams.generate_stream_id())

        assert response.status_code == 200
        assert await read_all(response) == b""

    async def test_resume_of_a_turn_dbos_does_not_know_is_204(self, durable_chat):
        response = await resume(durable_chat, streams.generate_stream_id())

        assert response.status_code == 204

    async def test_a_turn_cut_off_by_a_dead_worker_ends_with_an_error_and_no_new_call(
        self, durable_chat, user, monkeypatch
    ):
        from django_ai_sdk.durable.chat import write_turn_stream

        turn = ScriptedTurn(["never"])
        use_turn(monkeypatch, turn)
        thread_id = await a_thread(user)
        stream_id = await half_written_stream("half")

        await write_turn_stream(stream_id, thread_id, str(user.pk), [m.model_dump() for m in ask()])

        found = events(await read_all(await resume(durable_chat, stream_id)))
        assert turn.calls == 0
        assert deltas(found) == "half"
        assert any('"type":"error"' in data.replace(" ", "") for _, data in found)

    async def test_a_turn_that_ended_without_closing_its_stream_ends_with_an_error(
        self, durable_chat, user, monkeypatch
    ):
        from django_ai_sdk.durable import chat

        checked = []

        async def ended(stream_id):
            checked.append(stream_id)
            return False

        monkeypatch.setattr(chat, "is_turn_alive", ended)
        monkeypatch.setattr(streams, "TURN_CHECK_SECONDS", 0.05)
        thread_id = await a_thread(user)
        stream_id = await half_written_stream("half")
        await chat.set_active_stream(thread_id, stream_id)

        found = events(await read_all(await durable_chat.resume_view(thread_id, 0, user=user)))

        assert deltas(found) == "half"
        assert any('"type":"error"' in data.replace(" ", "") for _, data in found)
        assert checked
        assert await active_stream(thread_id) is None

    async def test_a_turn_that_closes_its_stream_as_it_ends_finishes_normally(
        self, durable_chat, monkeypatch
    ):
        from django_ai_sdk.durable import chat
        from durastream import AsyncStore

        store = AsyncStore(str(streams.get_root()))
        stream_id = streams.generate_stream_id()
        stream = await store.create(stream_id, streams.CONTENT_TYPE)
        await stream.append(format_sse({"type": "text-delta", "id": "t", "delta": "done"}))

        async def ended_and_closed(stream_id):
            await stream.close()
            return False

        monkeypatch.setattr(chat, "is_turn_alive", ended_and_closed)
        monkeypatch.setattr(streams, "TURN_CHECK_SECONDS", 0.05)

        found = events(await read_all(await resume(durable_chat, stream_id)))
        await store.close()

        assert deltas(found) == "done"
        assert not any('"type":"error"' in data.replace(" ", "") for _, data in found)

    async def test_a_busy_stream_does_not_check_the_turn(self, durable_chat, monkeypatch):
        from django_ai_sdk.durable import chat

        checked = []

        async def alive(stream_id):
            checked.append(stream_id)
            return True

        monkeypatch.setattr(chat, "is_turn_alive", alive)
        stream_id = await half_written_stream("busy")
        async with streams.open_store() as store:
            stream = await streams.open_stream(store, stream_id)
            chunks = chat.follow_turn(durable_chat, stream, 0, None)
            first = await anext(chunks)
            await chunks.aclose()

        assert deltas(events(first)) == "busy"
        assert checked == []

    async def test_without_a_worker_the_turn_fails_at_once_and_is_not_queued(
        self, durable_chat, user, monkeypatch
    ):
        from django_ai_sdk.durable import runtime

        enqueued = []

        async def enqueue(*args, **kwargs):
            enqueued.append(kwargs["workflow_id"])

        monkeypatch.setattr(runtime, "enqueue", enqueue)
        monkeypatch.setattr(runtime, "is_worker_missing", lambda: True)
        thread_id = await a_thread(user)

        found = events(await read_all(await durable_chat.as_view(ask(), thread_id=thread_id, user=user)))

        assert enqueued == []
        assert await active_stream(thread_id) is None
        assert any('"type":"error"' in data.replace(" ", "") for _, data in found)


@pytest.mark.django_db(transaction=True)
class TestWorkerPresence:
    @pytest.mark.skipif("is_postgres()", reason="off Postgres only")
    def test_off_postgres_the_worker_is_never_called_missing(self):
        assert runtime.is_worker_missing() is False

    @pytest.mark.skipif("not is_postgres()", reason="Postgres only")
    def test_without_a_worker_holding_the_lock_the_worker_is_missing(self):
        assert runtime.is_worker_missing() is True

    @pytest.mark.skipif("not is_postgres()", reason="Postgres only")
    def test_a_worker_holding_the_lock_is_seen(self):
        from django.db import DEFAULT_DB_ALIAS, connections

        worker_connection = connections.create_connection(DEFAULT_DB_ALIAS)
        try:
            with worker_connection.cursor() as cursor:
                cursor.execute(
                    "SELECT pg_advisory_lock(hashtext(%s))", [runtime.get_worker_lock_key()]
                )
            assert runtime.is_worker_missing() is False
        finally:
            worker_connection.close()


async def resume(agent, stream_id):
    from django_ai_sdk.durable.chat import resume_turn

    return await resume_turn(agent, stream_id, 0)


async def half_written_stream(text: str) -> str:
    from durastream import AsyncStore

    stream_id = streams.generate_stream_id()
    store = AsyncStore(str(streams.get_root()))
    stream = await store.create(stream_id, streams.CONTENT_TYPE)
    await stream.append(format_sse({"type": "text-delta", "id": "t", "delta": text}))
    await store.close()
    return stream_id


async def is_none(value) -> bool:
    return await value is None


@pytest.mark.django_db(transaction=True)
class TestDurableChatOff:
    async def test_with_the_setting_off_the_turn_streams_in_the_request(
        self, settings, user, monkeypatch
    ):
        settings.AI_SDK_DURABLE_STREAMS = False
        turn = ScriptedTurn(["direct"])
        use_turn(monkeypatch, turn)
        agent = StreamAgent()
        thread_id = await a_thread(user)

        found = events(await read_all(await agent.as_view(ask(), thread_id=thread_id, user=user)))

        assert deltas(found) == "direct"
        assert all(event_id is None for event_id, _ in found)

    async def test_resume_and_stop_do_nothing(self, settings, user):
        settings.AI_SDK_DURABLE_STREAMS = False
        agent = StreamAgent()
        thread_id = await a_thread(user)

        assert (await agent.resume_view(thread_id, 0, user=user)).status_code == 204
        assert await agent.stop_turn(thread_id, user=user) is False


class TestSettings:
    def test_on_without_path_or_package_or_worker_is_an_error(self, settings, monkeypatch):
        from django_ai_sdk.checks import check_durable_streams

        settings.AI_SDK_DURABLE_STREAMS = True
        settings.AI_SDK_DURABLE_STREAMS_PATH = ""
        monkeypatch.setattr("importlib.util.find_spec", lambda name: None)
        monkeypatch.setattr("django.apps.apps.is_installed", lambda name: False)
        monkeypatch.setattr("django_ai_sdk.checks.can_lock_files", lambda: True)

        assert {e.id for e in check_durable_streams()} == {
            "ai_sdk.E020",
            "ai_sdk.E021",
            "ai_sdk.E022",
        }

    def test_on_without_flock_is_an_error(self, settings, tmp_path, monkeypatch):
        from django_ai_sdk.checks import check_durable_streams

        settings.AI_SDK_DURABLE_STREAMS = True
        settings.AI_SDK_DURABLE_STREAMS_PATH = str(tmp_path)
        monkeypatch.setattr("django.apps.apps.is_installed", lambda name: True)
        monkeypatch.setattr("django_ai_sdk.checks.can_lock_files", lambda: False)

        assert [e.id for e in check_durable_streams()] == ["ai_sdk.E023"]

    def test_off_is_never_an_error(self, settings):
        from django_ai_sdk.checks import check_durable_streams

        settings.AI_SDK_DURABLE_STREAMS = False

        assert check_durable_streams() == []

    @pytest.mark.parametrize(
        ("query", "header", "offset"),
        [({"offset": "5"}, None, 5), ({}, "4", 5), ({}, None, 0), ({"offset": "x"}, None, 0)],
    )
    def test_the_resume_offset(self, rf, query, header, offset):
        from django_ai_sdk.views.chat import get_resume_offset

        headers = {"HTTP_LAST_EVENT_ID": header} if header else {}
        assert get_resume_offset(rf.get("/", query, **headers)) == offset


@needs_flock
class TestDeleteFinishedStreams:
    async def test_only_closed_streams_past_their_grace_are_deleted(
        self, settings, tmp_path, monkeypatch
    ):
        settings.AI_SDK_DURABLE_STREAMS_PATH = str(tmp_path)
        from durastream import AsyncStore

        store = AsyncStore(str(tmp_path))
        done = await store.create("turn-done")
        await done.close()
        await store.create("turn-running")
        fresh = await store.create("turn-fresh")
        await fresh.close()
        await store.close()
        old = time.time() - streams.KEEP_CLOSED_SECONDS - 5
        os.utime(tmp_path / "streams" / "turn-done.log", (old, old))
        os.utime(tmp_path / "streams" / "turn-running.log", (old, old))

        assert await streams.delete_finished_streams() == 1
        store = AsyncStore(str(tmp_path))
        assert await store.list() == ["turn-fresh", "turn-running"]
        await store.close()


@needs_flock
@pytest.mark.django_db(transaction=True)
class TestEndpoints:
    @pytest.mark.parametrize("prefix", ["/api", "/drf"])
    async def test_resume_is_204_and_stop_is_204_without_a_running_turn(
        self, durable_chat, user, async_client, prefix
    ):
        thread_id = await a_thread(user)
        await async_client.aforce_login(user)

        resumed = await async_client.get(f"{prefix}/threads/{thread_id}/stream/?offset=3")
        stopped = await async_client.post(f"{prefix}/threads/{thread_id}/stop/")

        assert resumed.status_code == 204
        assert stopped.status_code == 204

    @pytest.mark.parametrize("prefix", ["/api", "/drf"])
    async def test_someone_else_s_thread_is_refused(
        self, durable_chat, user, django_user_model, async_client, prefix
    ):
        thread_id = await a_thread(user)
        other = await django_user_model.objects.acreate_user(email="other@example.com")
        await async_client.aforce_login(other)

        resumed = await async_client.get(f"{prefix}/threads/{thread_id}/stream/")
        stopped = await async_client.post(f"{prefix}/threads/{thread_id}/stop/")

        assert resumed.status_code in (403, 404)
        assert stopped.status_code in (403, 404)
