from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest
from haystack.tools import Tool

from django_ai_sdk.adapters.citations import SourceRegistry
from django_ai_sdk.agents import Agent
from django_ai_sdk.common import ChatMessage
from django_ai_sdk.conversation.models import Thread
from django_ai_sdk.memories.models import Entry, ThreadMemory
from django_ai_sdk.permissions import AllowAll
from django_ai_sdk.testing import FakeLLM
from tests.factories.db import MemoryFactory
from tests.mocks.permissions import memory_permissions


def a_tool(name: str) -> Tool:
    return Tool(
        name=name,
        description=name,
        parameters={"type": "object", "properties": {}},
        function=lambda: name,
    )


class Plain(Agent):
    _skip_auto_register = True
    permissions = [AllowAll]
    name = "plain"
    model = "fake"
    title_generation = False
    llm = FakeLLM("ok")
    shared_tools = [a_tool("lookup")]

    async def get_tools(self, thread_id="", user=None):
        return self.shared_tools


class WithRag(Plain):
    name = "with-rag"
    rag_provider = object()
    rag_calls: list[dict] = []

    async def get_rag_tools(self, thread_id, **kwargs):
        self.rag_calls.append({"thread_id": thread_id, **kwargs})
        return [a_tool("search_memory")] if thread_id else []


class OwnToolNamedLikeRag(Plain):
    name = "own-tool-named-like-rag"
    shared_tools = [a_tool("search_memory")]


class ToolListedTwice(Plain):
    name = "tool-listed-twice"
    shared_tools = [a_tool("lookup"), a_tool("lookup")]


async def build_spec_tool(_agent, _memory_id, *, spec, **kwargs) -> Tool:
    return a_tool(spec.name)


def tool_names(adapter) -> list[str]:
    return [tool.name for tool in adapter.agent_component.tools]


async def stream_a_turn(adapter) -> list:
    return [event async for event in adapter.stream([ChatMessage(role="user", content="hi")])]


@pytest.mark.django_db(transaction=True)
class TestDefaultPipeline:
    async def test_rag_tools_join_the_agents_tools_with_the_turns_registry(self):
        WithRag.rag_calls = []

        adapter = await WithRag().get_pipeline_adapter(thread_id="t1")

        assert tool_names(adapter) == ["lookup", "search_memory"]
        [call] = WithRag.rag_calls
        assert call["thread_id"] == "t1"
        assert isinstance(adapter.citation_registry, SourceRegistry)
        assert call["citation_registry"] is adapter.citation_registry
        assert call["citation_formatter"] is not None

    async def test_an_agent_without_rag_gets_only_its_tools_and_a_registry(self):
        adapter = await Plain().get_pipeline_adapter(thread_id="t1")

        assert tool_names(adapter) == ["lookup"]
        assert isinstance(adapter.citation_registry, SourceRegistry)

    async def test_none_from_get_citation_registry_turns_citations_off(self):
        class NoCitations(WithRag):
            def get_citation_registry(self):
                return None

        WithRag.rag_calls = []

        adapter = await NoCitations().get_pipeline_adapter(thread_id="t1")

        assert adapter.citation_registry is None
        assert WithRag.rag_calls[0]["citation_registry"] is None

    async def test_the_list_get_tools_returns_is_not_changed(self):
        await WithRag().get_pipeline_adapter(thread_id="t1")

        assert [tool.name for tool in Plain.shared_tools] == ["lookup"]

    async def test_a_rag_tool_named_like_an_own_tool_is_left_out_with_a_warning(self, caplog):
        memory = await MemoryFactory.acreate(name="Memory")
        await Entry.objects.acreate(memory=memory, content="doc")
        thread = await Thread.objects.acreate()
        await ThreadMemory.objects.acreate(thread=thread, memory=memory, active=True)
        agent = OwnToolNamedLikeRag()
        agent.rag_provider = MagicMock(get_tool=AsyncMock(side_effect=build_spec_tool))

        with memory_permissions("django_ai_sdk.permissions.AllowAll"):
            adapter = await agent.get_pipeline_adapter(thread_id=str(thread.id))
        events = await stream_a_turn(adapter)

        assert tool_names(adapter) == ["search_memory"]
        assert adapter.agent_component.tools[0] is OwnToolNamedLikeRag.shared_tools[0]
        assert "ErrorEvent" not in [type(event).__name__ for event in events]
        assert "more than one tool named 'search_memory'" in caplog.text

    async def test_a_tool_listed_twice_is_offered_once_with_a_warning(self, caplog):
        adapter = await ToolListedTwice().get_pipeline_adapter(thread_id="t1")

        assert tool_names(adapter) == ["lookup"]
        assert "'ToolListedTwice' has more than one tool named 'lookup'" in caplog.text
