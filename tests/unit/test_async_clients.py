"""A sync view calls a run through async_to_sync, so each call gets its own event loop."""

import asyncio
import gc
import json
import threading
import time
import warnings
import weakref
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from asgiref.sync import async_to_sync
from haystack.utils import Secret

from django_ai_sdk import Agent
from django_ai_sdk.common import ChatMessage
from django_ai_sdk.events import TextChunkEvent
from django_ai_sdk.generators import openai_chat
from django_ai_sdk.oversight.judges.base import per_loop


def chunk(**choice):
    return {"id": "x", "object": "chat.completion.chunk", "created": 0, "model": "m",
            "choices": [{"index": 0, **choice}]}


class FakeOpenAI(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"  # keeps the connection open, as the real API does
    delays: list[float] = []

    def do_POST(self):
        asked = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        time.sleep(self.delays.pop(0) if self.delays else 0)
        if asked.get("stream"):
            events = [
                chunk(delta={"role": "assistant", "content": "hi"}, finish_reason=None),
                chunk(delta={}, finish_reason="stop"),
            ]
            body = "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n"
            self.reply(body.encode(), "text/event-stream")
            return
        message = {"role": "assistant", "content": "hi"}
        completion = {"id": "x", "object": "chat.completion", "created": 0, "model": "m",
                      "choices": [{"index": 0, "message": message, "finish_reason": "stop"}]}
        self.reply(json.dumps(completion).encode(), "application/json")

    def reply(self, body, content_type):
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture
def api():
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeOpenAI)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}/v1"
    server.shutdown()
    server.server_close()


def generator(api):
    return openai_chat(model="m", api_base_url=api, api_key=Secret.from_token("k"))


def agent_on(llm):
    class Plain(Agent):
        _skip_auto_register = True
        name = "plain"
        model = "m"
        oversight = False

        def get_llm(self, **kwargs):
            return llm()

    return Plain()


def ask():
    return [ChatMessage(id="1", role="user", content="hi")]


async def streamed(agent):
    adapter = await agent.get_pipeline_adapter()
    return "".join([e.content async for e in adapter.stream(ask()) if isinstance(e, TextChunkEvent)])


@pytest.mark.django_db(transaction=True)
class TestRunClients:
    def test_a_run_closes_the_client_it_opened(self, api):
        agent = agent_on(lambda: generator(api))

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ResourceWarning)
            for _ in range(2):
                assert async_to_sync(agent.run)(ask()) == "hi"
            gc.collect()

        assert [w for w in caught if issubclass(w.category, ResourceWarning)] == []

    def test_a_generator_kept_by_the_host_runs_on_each_new_loop(self, api):
        kept = generator(api)
        agent = agent_on(lambda: kept)

        assert async_to_sync(agent.run)(ask()) == "hi"
        assert async_to_sync(agent.run)(ask()) == "hi"
        assert kept.async_client is None

    def test_a_client_open_before_the_run_is_left_open(self, api):
        kept = generator(api)
        agent = agent_on(lambda: kept)

        async def warmed_then_run():
            await kept.warm_up_async()
            client = kept.async_client
            assert await agent.run(ask()) == "hi"
            assert kept.async_client is client
            await kept.close_async()

        async_to_sync(warmed_then_run)()

    def test_runs_sharing_a_generator_close_it_when_the_last_ends(self, api, monkeypatch):
        monkeypatch.setattr(FakeOpenAI, "delays", [0.1, 0.6])  # the first run ends first
        kept = generator(api)
        agent = agent_on(lambda: kept)

        async def overlapping():
            async def later():
                await asyncio.sleep(0.05)
                return await agent.run(ask())

            return await asyncio.gather(agent.run(ask()), later())

        assert async_to_sync(overlapping)() == ["hi", "hi"]
        assert kept.async_client is None

    def test_a_stream_closes_the_client_it_opened(self, api):
        kept = generator(api)
        agent = agent_on(lambda: kept)

        assert async_to_sync(streamed)(agent) == "hi"
        assert async_to_sync(streamed)(agent) == "hi"
        assert kept.async_client is None


def test_per_loop_drops_what_an_ended_loop_kept():
    cache = weakref.WeakKeyDictionary()

    async def held():
        return per_loop(cache, "", asyncio.get_running_loop)

    for _ in range(3):
        asyncio.run(held())

    assert len(cache) == 1
