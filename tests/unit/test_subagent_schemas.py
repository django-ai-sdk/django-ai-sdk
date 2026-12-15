from __future__ import annotations

import json
from typing import Any
from unittest.mock import MagicMock, patch
from uuid import uuid4

import pytest
from django_ai_sdk import Agent, SubAgent
from django_ai_sdk.agents.models import AgentSettings, AgentUser
from django_ai_sdk.agents.registry import registry
from django_ai_sdk.agents.runtime import RuntimeAgent
from django_ai_sdk.agents.services import AgentService
from django_ai_sdk.agents.subagent import build_subagent
from django_ai_sdk.agents.schemas import SUBAGENTS, as_subagent, dump_subagents
from django_ai_sdk.errors import UserError
from django_ai_sdk.protocols.vercel import VercelProtocolHandler
from django_ai_sdk.storage.memory import MemoryStorageAdapter
from haystack.components.generators.chat import MockChatGenerator
from haystack.dataclasses import ChatMessage, ToolCall
from haystack.tools import Tool
from pydantic import ValidationError

from tests.factories.db import UserFactory
from tests.urls import api

MOCK_MODEL = "gpt-4o-mini"
JSON = "application/json"


def report_weather(city: str) -> str:
    return f"{city}: sunny"


def weather_tool(**context: Any) -> Tool:
    return Tool(
        name="get_weather",
        description="Get the weather for a city",
        parameters={
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
        function=report_weather,
    )


def weather_call(call_id: str) -> ChatMessage:
    return ChatMessage.from_assistant(
        tool_calls=[ToolCall(tool_name="get_weather", arguments={"city": "x"}, id=call_id)]
    )


def mock_llm() -> MockChatGenerator:
    return MockChatGenerator(responses=["ok"])


class ForecastAgent(Agent):
    name = "Forecast"
    description = "Knows the weather."
    model = MOCK_MODEL
    hidden = True
    protocol = VercelProtocolHandler
    storage_adapter = MemoryStorageAdapter
    tools = [weather_tool]


class PlannerAgent(Agent):
    name = "Planner"
    model = MOCK_MODEL
    protocol = VercelProtocolHandler
    storage_adapter = MemoryStorageAdapter
    agents = [
        SubAgent(
            agent=ForecastAgent, description="Use this when asked about rain.", max_tool_calls=2
        )
    ]


@pytest.fixture
def forecast_registered() -> Any:
    with (
        patch.object(registry, "_initialized", True),
        patch.dict(registry._classes, {ForecastAgent().agent_id: ForecastAgent}),
        patch.dict(registry._instances),
    ):
        yield


def budget_of(agent: Any) -> list[int]:
    return [
        hook.max_tool_calls
        for hook in agent.hooks["before_tool"]
        if type(hook).__name__ == "ToolCallBudgetHook"
    ]


def runtime_row(name: str, **fields: Any) -> AgentSettings:
    return AgentSettings(name=name, slug=str(uuid4()), agent="test", **fields)


class TestSubAgentSpec:
    def test_plain_forms_read_as_a_spec_with_the_defaults(self):
        assert as_subagent(ForecastAgent) == SubAgent(agent=ForecastAgent)
        assert as_subagent("forecast") == SubAgent(agent="forecast")
        spec = SubAgent(agent=ForecastAgent, max_tool_calls=3)
        assert as_subagent(spec) is spec

    def test_max_tool_calls_must_be_positive(self):
        with pytest.raises(ValueError):
            SubAgent(agent=ForecastAgent, max_tool_calls=0)

    def test_legacy_ids_are_normalized_to_objects(self):
        assert dump_subagents(["a1", {"agent": "b2", "max_tool_calls": 4}]) == [
            {"agent": "a1", "description": "", "max_tool_calls": None},
            {"agent": "b2", "description": "", "max_tool_calls": 4},
        ]

    @pytest.mark.parametrize(
        "entry",
        ["", {"agent": ""}, {"agent": "a", "max_tool_calls": 0}, {"agent": "a", "x": 1}, 3],
    )
    def test_a_bad_entry_is_refused(self, entry):
        with pytest.raises(ValidationError):
            SUBAGENTS.validate_python([entry])

    def test_the_api_schema_takes_the_agent_as_a_string(self):
        schema = api.get_openapi_schema()["components"]["schemas"]["SubAgent"]

        assert schema["properties"]["agent"] == {"minLength": 1, "title": "Agent", "type": "string"}
        assert schema["required"] == ["agent"]


class TestClassForm:
    @pytest.mark.asyncio
    async def test_the_description_overrides_the_subagents_own(self):
        with patch("django_ai_sdk.agents.base.Agent.get_llm", return_value=mock_llm()):
            tools = await PlannerAgent().get_agent_tools(
                thread_id="t1", user=MagicMock(is_authenticated=True)
            )

        assert [(t.name, t.description) for t in tools] == [
            ("forecast", "Use this when asked about rain.")
        ]

    def test_the_roster_shows_the_description_override(self):
        assert "- Forecast: Use this when asked about rain." in PlannerAgent().get_system_prompt()

    @pytest.mark.asyncio
    async def test_a_plain_class_keeps_its_own_description(self):
        class Coordinator(PlannerAgent):
            agents = [ForecastAgent]

        with patch("django_ai_sdk.agents.base.Agent.get_llm", return_value=mock_llm()):
            tools = await Coordinator().get_agent_tools(
                thread_id="t1", user=MagicMock(is_authenticated=True)
            )

        assert [t.description for t in tools] == ["Knows the weather."]

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("forecast_registered")
    async def test_a_string_names_a_registered_agent_by_id_or_name(self):
        class Coordinator(PlannerAgent):
            agents = [ForecastAgent().agent_id, SubAgent(agent="Forecast", description="dupe")]

        with patch("django_ai_sdk.agents.base.Agent.get_llm", return_value=mock_llm()):
            tools = await Coordinator().get_agent_tools(
                thread_id="t1", user=MagicMock(is_authenticated=True)
            )

        assert [(t.name, t.description) for t in tools] == [("forecast", "Knows the weather.")]

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("forecast_registered")
    async def test_an_unknown_string_is_skipped(self):
        class Coordinator(PlannerAgent):
            agents = ["no-such-agent"]

        with patch("django_ai_sdk.agents.base.Agent.get_llm", return_value=mock_llm()):
            tools = await Coordinator().get_agent_tools(
                thread_id="t1", user=MagicMock(is_authenticated=True)
            )

        assert tools == []


class TestMaxToolCalls:
    @pytest.mark.asyncio
    async def test_the_spec_replaces_the_subagents_own_cap(self):
        with patch("django_ai_sdk.agents.base.Agent.get_llm", return_value=mock_llm()):
            capped, _ = await build_subagent(ForecastAgent, max_tool_calls=2)
            default, _ = await build_subagent(ForecastAgent)

        assert budget_of(capped) == [2]
        assert budget_of(default) == [6]

    @pytest.mark.asyncio
    async def test_a_delegated_run_stops_calling_tools_at_the_cap(self):
        llm = MockChatGenerator(
            responses=[
                weather_call("c1"),
                weather_call("c2"),
                weather_call("c3"),
                ChatMessage.from_assistant("Sunny."),
            ]
        )
        with patch("django_ai_sdk.agents.base.Agent.get_llm", return_value=llm):
            agent, _ = await build_subagent(ForecastAgent, max_tool_calls=1)

        result = agent.run(messages=[], task="weather?")

        assert result["tool_call_counts"]["get_weather"] == 1


@pytest.mark.django_db(transaction=True)
class TestRuntimeForm:
    @pytest.mark.asyncio
    async def test_stored_subagents_become_tools_with_their_settings(self):
        helper = runtime_row("Helper", is_public=True)
        legacy = runtime_row("Legacy", is_public=True)
        await helper.asave()
        await legacy.asave()
        own = runtime_row(
            "Coordinator",
            subagents=[
                {"agent": str(helper.id), "description": "Ask for help.", "max_tool_calls": 3},
                str(legacy.id),
            ],
        )

        with (
            patch("django_ai_sdk.agents.base.Agent.get_llm", return_value=mock_llm()),
            patch("django_ai_sdk.agents.subagent.build_subagent", wraps=build_subagent) as built,
        ):
            tools = await RuntimeAgent(own).get_agent_tools(
                thread_id="t1", user=MagicMock(is_authenticated=True)
            )

        assert [(t.name, t.description) for t in tools] == [
            ("helper", "Ask for help."),
            ("legacy", "Delegate this task to RuntimeAgent."),
        ]
        assert [call.kwargs["max_tool_calls"] for call in built.call_args_list] == [3, None]

    @pytest.mark.asyncio
    async def test_an_inactive_runtime_subagent_is_not_offered(self):
        off = runtime_row("Off", is_public=True, active=False)
        await off.asave()
        coordinator = RuntimeAgent(runtime_row("Coordinator", subagents=[str(off.id)]))
        coordinator.agents = [RuntimeAgent(off)]

        tools = await coordinator.get_agent_tools(
            thread_id="t1", user=MagicMock(is_authenticated=True)
        )

        assert tools == []

    @pytest.mark.asyncio
    async def test_a_private_runtime_subagent_is_only_offered_to_its_members(self):
        private = runtime_row("Private")
        await private.asave()
        member, stranger = await UserFactory.acreate(), await UserFactory.acreate()
        await AgentUser.objects.acreate(agent=private, user=member)
        own = runtime_row("Coordinator", subagents=[{"agent": str(private.id)}])

        with patch("django_ai_sdk.agents.base.Agent.get_llm", return_value=mock_llm()):
            for_member = await RuntimeAgent(own).get_agent_tools(thread_id="t1", user=member)
            for_stranger = await RuntimeAgent(own).get_agent_tools(thread_id="t1", user=stranger)

        assert [t.name for t in for_member] == ["private"]
        assert for_stranger == []

    @pytest.mark.asyncio
    async def test_the_service_stores_legacy_ids_as_objects(self):
        user = await UserFactory.acreate()

        config = await AgentService.create_runtime_agent(
            {"name": "x", "subagents": ["a1"]}, user=user
        )
        updated = await AgentService.update_runtime_agent(
            str(config.id), {"subagents": [{"agent": "b2", "max_tool_calls": 5}]}, user=user
        )

        assert config.subagents == [{"agent": "a1", "description": "", "max_tool_calls": None}]
        assert updated.subagents == [{"agent": "b2", "description": "", "max_tool_calls": 5}]
        with pytest.raises(UserError):
            await AgentService.update_runtime_agent(
                str(config.id), {"subagents": [{"agent": "b2", "max_tool_calls": 0}]}, user=user
            )


@pytest.mark.django_db(transaction=True)
class TestRuntimeEndpoints:
    @pytest.fixture
    def config(self, users):
        config = AgentSettings.objects.create(name="Mine", model="m", slug="mine")
        AgentUser.objects.create(agent=config, user=users[0], can_manage=True)
        return config

    @pytest.mark.parametrize("prefix", ["/api/agents/runtimes", "/drf/runtime-agents"])
    def test_a_patch_takes_legacy_ids_and_returns_objects(self, client, users, config, prefix):
        client.force_login(users[0])
        body = {"subagents": ["a1", {"agent": "b2", "description": "d", "max_tool_calls": 2}]}

        response = client.patch(f"{prefix}/{config.id}/", data=json.dumps(body), content_type=JSON)

        expected = [
            {"agent": "a1", "description": "", "max_tool_calls": None},
            {"agent": "b2", "description": "d", "max_tool_calls": 2},
        ]
        assert response.status_code == 200, response.content
        assert response.json()["subagents"] == expected
        assert client.get(f"{prefix}/{config.id}/").json()["subagents"] == expected
        config.refresh_from_db()
        assert config.subagents == expected

    @pytest.mark.parametrize(
        ("prefix", "status"), [("/api/agents/runtimes", 422), ("/drf/runtime-agents", 400)]
    )
    def test_a_bad_subagent_is_refused(self, client, users, config, prefix, status):
        client.force_login(users[0])
        body = {"subagents": [{"agent": "a1", "max_tool_calls": 0}]}

        response = client.patch(f"{prefix}/{config.id}/", data=json.dumps(body), content_type=JSON)

        assert response.status_code == status, response.content

    @pytest.mark.parametrize("prefix", ["/api/agents/runtimes", "/drf/runtime-agents"])
    def test_a_created_agent_stores_its_subagents(self, client, users, prefix):
        client.force_login(users[0])
        body = {"name": "New", "subagents": ["a1"]}

        response = client.post(f"{prefix}/", data=json.dumps(body), content_type=JSON)

        assert response.status_code in (200, 201), response.content
        assert response.json()["subagents"] == [
            {"agent": "a1", "description": "", "max_tool_calls": None}
        ]
