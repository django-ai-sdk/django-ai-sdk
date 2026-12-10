from __future__ import annotations

import pytest
from haystack.tools import Tool

from django_ai_sdk.adapters.citations import SourceRegistry
from django_ai_sdk.agents import Agent
from django_ai_sdk.common import ChatMessage
from django_ai_sdk.permissions import AllowAll
from django_ai_sdk.testing import FakeLLM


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


class OwnToolNamedLikeRag(WithRag):
    name = "own-tool-named-like-rag"
    shared_tools = [a_tool("search_memory")]


class ToolListedTwice(Plain):
    name = "tool-listed-twice"
    shared_tools = [a_tool("lookup"), a_tool("lookup")]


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

    async def test_an_own_tool_named_like_a_rag_tool_is_kept_twice(self):
        adapter = await OwnToolNamedLikeRag().get_pipeline_adapter(thread_id="t1")

        assert tool_names(adapter) == ["search_memory", "search_memory"]

    async def test_a_tool_listed_twice_is_kept_twice(self):
        adapter = await ToolListedTwice().get_pipeline_adapter(thread_id="t1")

        assert tool_names(adapter) == ["lookup", "lookup"]

    @pytest.mark.parametrize(
        ("agent_class", "duplicate"),
        [(OwnToolNamedLikeRag, "search_memory"), (ToolListedTwice, "lookup")],
    )
    async def test_duplicate_tool_names_fail_the_turn_with_an_unknown_error(
        self, agent_class, duplicate, caplog
    ):
        adapter = await agent_class().get_pipeline_adapter(thread_id="t1")

        events = await stream_a_turn(adapter)

        assert [type(event).__name__ for event in events] == [
            "MessageStartEvent",
            "ErrorEvent",
            "StreamEndEvent",
        ]
        assert events[1].error_code == "unknown"
        assert f"Duplicate tool names found: {{'{duplicate}'}}" in caplog.text
