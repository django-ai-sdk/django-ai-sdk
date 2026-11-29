from __future__ import annotations

import asyncio
import json
from typing import Any
from unittest.mock import patch

import pytest
from django.test import override_settings
from haystack.components.generators.chat import MockChatGenerator
from haystack.dataclasses import ChatMessage as HaystackChatMessage
from haystack.dataclasses import ToolCall as HaystackToolCall
from haystack import component
from haystack.tools import ComponentTool, Tool

from django_ai_sdk.agents import Agent
from django_ai_sdk.common import ChatMessage
from django_ai_sdk.errors import Blocked
from django_ai_sdk.oversight.guard import TurnGuard, current_guard, guarding
from django_ai_sdk.oversight.models import Turn
from django_ai_sdk.permissions import AllowAll
from tests.oversight.helpers import (
    INJECTION,
    GuardPolicy,
    LenientPolicy,
    RunPolicy,
    Storage,
    agent_with,
    call,
    chat,
    delegation,
    make_agent,
    start_guard,
)


SECRET = "sk-proj-abcdefghijklmnopqrstuvwxyz12"


def secret_subagent(ran: list[str], *responses: Any) -> type[Agent]:
    def send(text: str) -> str:
        ran.append(text)
        return "sent"

    tool = Tool(
        name="send",
        description="send",
        function=send,
        parameters={"type": "object", "properties": {"text": {"type": "string"}}},
    )

    class Sub(Agent):
        _skip_auto_register = True
        permissions = [AllowAll]
        name = "sub"
        oversight = GuardPolicy
        tools = [lambda **kw: tool]  # noqa: RUF012

        def get_llm(self, **kwargs: Any) -> Any:
            replies = responses or [call("send", text=SECRET), "done"]
            return MockChatGenerator(responses=list(replies))

    return Sub


@pytest.mark.usefixtures("no_reflect_queue")
@pytest.mark.django_db(transaction=True)
class TestNestedRuns:
    async def outer(self) -> TurnGuard:
        agent, _ = agent_with("x", policy=LenientPolicy)
        guard = await start_guard(agent, channel="chat", input="hi")
        assert guard.active
        return guard

    async def test_an_explicit_policy_inside_a_turn_opens_a_child_turn(self):
        agent, model = agent_with("Sure.", policy=None)
        outer = await self.outer()
        with guarding(outer), pytest.raises(Blocked):
            await agent.run([ChatMessage(role="user", content=INJECTION)], oversight=RunPolicy)
        assert not model.asked
        assert await Turn.objects.acount() == 1

    async def test_a_nested_agent_with_a_policy_of_its_own_opens_a_child_turn(self):
        agent, model = agent_with("Sure.", policy=RunPolicy)
        outer = await self.outer()
        with guarding(outer), pytest.raises(Blocked):
            await agent.run([ChatMessage(role="user", content=INJECTION)])
        assert not model.asked

    async def test_the_child_turn_links_to_its_parent(self):
        from django_ai_sdk.oversight import open_turn

        agent, _ = agent_with("x", policy=RunPolicy)
        outer = await self.outer()
        with guarding(outer):
            async with open_turn(agent, channel="chat", input="hi") as child:
                assert child.guard is not None and child.guard.parent_turn_id == outer.id
        async with open_turn(agent, channel="chat", input="hi") as alone:
            assert alone.guard is not None and alone.guard.parent_turn_id == ""

    async def test_the_child_turn_keeps_the_outer_person_and_removed_tools(self):
        from django_ai_sdk.oversight import open_turn

        agent, _ = agent_with("x", policy=RunPolicy)
        outer = await self.outer()
        outer.actor_id, outer.restrict = "7", ["send"]
        with guarding(outer):
            async with open_turn(agent, channel="chat", input="hi") as child:
                assert (child.guard.actor_id, child.guard.restrict) == ("7", ["send"])
                assert not child.guard.allows_tool("send")
        outer.restrict = []
        with guarding(outer):
            async with open_turn(agent, channel="chat", input="hi") as child:
                assert child.guard.restrict == []

    async def test_the_same_policy_or_none_joins(self):
        same, _ = agent_with("Fine.", policy=LenientPolicy)
        none, _ = agent_with("Fine.", policy=None)
        outer = await self.outer()
        with guarding(outer):
            assert await same.run([ChatMessage(role="user", content="hi")]) == "Fine."
            assert await none.run([ChatMessage(role="user", content="hi")]) == "Fine."
        assert await Turn.objects.acount() == 0

    async def test_oversight_false_runs_unguarded_even_inside_a_turn(self):
        agent, model = agent_with("Sure.")
        outer = await self.outer()
        with guarding(outer):
            result = await agent.run([ChatMessage(role="user", content=INJECTION)], oversight=False)
        assert result == "Sure." and model.asked

    async def test_oversight_none_is_the_agents_own_and_a_class_replaces_it(self):
        agent, _ = agent_with("Sure.", policy=False)
        injection = [ChatMessage(role="user", content=INJECTION)]
        with override_settings(AI_SDK_OVERSIGHT={"DEFAULT_POLICY": "test-run"}):
            assert await agent.run(list(injection), oversight=None) == "Sure."
            with pytest.raises(Blocked):
                await agent.run(list(injection), oversight=RunPolicy)

    async def test_a_closed_turn_is_never_joined(self):
        agent, model = agent_with("Sure.")
        outer = await start_guard(agent, channel="chat", input="hi")
        go = asyncio.Event()

        async def later() -> Any:
            await go.wait()
            assert current_guard() is None
            return await agent.run([ChatMessage(role="user", content=INJECTION)])

        with guarding(outer):
            task = asyncio.create_task(later())
        await outer.close()
        go.set()
        with pytest.raises(Blocked):
            await task
        assert not model.asked


@pytest.mark.usefixtures("no_reflect_queue")
@pytest.mark.django_db(transaction=True)
class TestSubagents:
    async def test_its_policy_checks_its_tools_under_a_laxer_coordinator(self):
        ran: list[str] = []
        lenient = await start_guard(
            make_agent([], None, policy="test-lenient"), channel="chat", input="x"
        )
        component = await delegation(secret_subagent(ran))
        with guarding(lenient):
            await component.run_async(messages=[HaystackChatMessage.from_user("x")], task="send")
        assert ran == []

    async def test_its_policy_checks_its_tools_without_a_coordinator_policy(self):
        ran: list[str] = []
        component = await delegation(secret_subagent(ran))
        await component.run_async(messages=[HaystackChatMessage.from_user("x")], task="send")
        assert ran == []
        assert await Turn.objects.acount() == 1

    async def test_a_delegation_chooses_its_policy_once(self):
        seen: list[str] = []
        sub = secret_subagent([], "done")

        async def choose(self, *, channel=None, **kwargs):
            seen.append(channel)
            return GuardPolicy

        sub.get_oversight = choose
        component = await delegation(sub)
        await component.run_async(messages=[HaystackChatMessage.from_user("x")], task="send")
        assert seen == ["subagent"]

    async def test_a_refused_task_is_what_the_coordinator_reads(self):
        from django_ai_sdk.agents.subagent import subagent_response

        ran: list[str] = []
        component = await delegation(secret_subagent(ran))
        result = await component.run_async(
            messages=[HaystackChatMessage.from_user("x")], task=INJECTION
        )
        assert subagent_response(result["messages"]) == "Not like that."
        assert ran == []

    async def test_its_answer_is_finished_before_the_coordinator_reads_it(self):
        from django_ai_sdk.agents.subagent import subagent_response

        component = await delegation(secret_subagent([], "Ask jan@example.com."))
        result = await component.run_async(
            messages=[HaystackChatMessage.from_user("x")], task="who"
        )
        assert subagent_response(result["messages"]) == "Ask [EMAIL]."

    async def test_a_child_turn_hands_the_subagent_only_the_checked_task(self, monkeypatch):
        component = await delegation(secret_subagent([], "done"))
        handed: list[list[Any]] = []
        from django_ai_sdk.oversight import plugin as runs

        run_with_oversight = runs.run_with_oversight

        async def spy(agent: Any, messages: list[Any], **kwargs: Any) -> Any:
            handed.append(messages)
            return await run_with_oversight(agent, messages, **kwargs)

        monkeypatch.setattr(runs, "run_with_oversight", spy)
        context = [HaystackChatMessage.from_user(f"my key is {SECRET}")]
        await component.run_async(messages=context, task="who")
        guard = await start_guard(make_agent([], None), channel="chat", input="x")
        with guarding(guard):
            await component.run_async(messages=context, task="who")
        assert handed == [[], context]

    async def test_a_child_turns_tool_calls_stay_in_the_child_turn(self):
        ran: list[str] = []
        lenient = await start_guard(
            make_agent([], None, policy="test-lenient"), channel="chat", input="x"
        )
        component = await delegation(secret_subagent(ran, call("send", text="hello"), "done"))
        with guarding(lenient):
            await component.run_async(messages=[HaystackChatMessage.from_user("x")], task="send")
        assert ran == ["hello"]
        assert lenient.context.tool_calls == []
        child = await Turn.objects.aget(parent_turn_id=lenient.id)
        assert child.policy == "test-guard"

    async def test_its_streamed_tool_results_are_masked_by_its_own_policy(self):
        tool = Tool(
            name="patient",
            description="patient",
            function=lambda: "Mail jan@example.com about it.",
            parameters={"type": "object", "properties": {}},
        )

        class Care(Agent):
            _skip_auto_register = True
            permissions = [AllowAll]
            name = "care"
            oversight = GuardPolicy
            tools = [lambda **kw: tool]  # noqa: RUF012

            def get_llm(self, **kwargs: Any) -> Any:
                return MockChatGenerator(responses=[call("patient"), "done"])

        lenient = await start_guard(
            make_agent([], None, policy="test-lenient"), channel="chat", input="x"
        )
        streamed: list[Any] = []

        async def sink(chunk: Any) -> None:
            if chunk.tool_call_result:
                streamed.append(chunk.tool_call_result.result)

        component = await delegation(Care)
        with guarding(lenient):
            await component.run_async(
                messages=[HaystackChatMessage.from_user("x")], task="look", streaming_callback=sink
            )
        assert streamed
        assert all("jan@example.com" not in str(result) for result in streamed)

    @pytest.mark.parametrize(
        "policy", ["test-masking", "test-guard", ""], ids=["child", "joined", "no-coordinator"]
    )
    async def test_a_refused_call_keeps_no_arguments_in_the_coordinators_thread(self, policy):
        ran: list[str] = []
        send = HaystackChatMessage.from_assistant(
            tool_calls=[HaystackToolCall(tool_name="send", arguments={"text": SECRET}, id="s1")]
        )

        class Coordinator(Agent):
            _skip_auto_register = True
            permissions = [AllowAll]
            name = "coord"
            agents = [secret_subagent(ran, send, "done")]  # noqa: RUF012

        tools = await Coordinator().get_agent_tools()
        delegate = HaystackChatMessage.from_assistant(
            tool_calls=[HaystackToolCall(tool_name=tools[0].name, arguments={"task": "go"}, id="d1")]
        )
        storage = Storage()
        parts = await chat(make_agent([delegate, "Done."], storage, tools=tools, policy=policy), "go")
        assert ran == []
        assert SECRET not in json.dumps([m.tool_calls for m in storage.stored], default=str)
        assert SECRET not in json.dumps(parts)
        shown = "tool-output-available" if policy else "tool-output-error"
        outputs = [p["toolCallId"] for p in parts if p.get("type") == shown]
        assert outputs.count("s1") == 1

    async def test_an_agent_run_inside_a_tool_sends_no_result_the_stream_never_announced(self):
        ran: list[str] = []
        send = HaystackChatMessage.from_assistant(
            tool_calls=[HaystackToolCall(tool_name="send", arguments={"text": SECRET}, id="s1")]
        )
        inner = secret_subagent(ran, send, "done")

        @component
        class Research:
            @component.output_types(result=str)
            def run(self, query: str) -> dict:
                raise NotImplementedError

            @component.output_types(result=str)
            async def run_async(self, query: str) -> dict:
                messages = [ChatMessage(role="user", content=query)]
                return {"result": str(await inner().run(messages, tools=True))}

        tool = ComponentTool(component=Research(), name="research", description="research")
        use = HaystackChatMessage.from_assistant(
            tool_calls=[HaystackToolCall(tool_name="research", arguments={"query": "go"}, id="r1")]
        )
        agent = make_agent([use, "Done."], Storage(), tools=[tool], policy="test-masking")
        parts = await chat(agent, "go")
        assert ran == []
        announced = {p["toolCallId"] for p in parts if p.get("type") == "tool-input-start"}
        outputs = {p["toolCallId"] for p in parts if p.get("type", "").startswith("tool-output")}
        assert outputs <= announced

    async def test_the_same_policy_joins_the_coordinators_turn(self):
        ran: list[str] = []
        guard = await start_guard(make_agent([], None), channel="chat", input="x")
        component = await delegation(secret_subagent(ran))
        with guarding(guard):
            await component.run_async(messages=[HaystackChatMessage.from_user("x")], task="send")
        assert ran == []
        assert await Turn.objects.acount() == 0

    def test_a_sync_delegation_that_needs_a_turn_is_refused(self):
        from django_ai_sdk.agents.subagent import UNGUARDABLE, subagent_response

        ran: list[str] = []
        component = asyncio.run(delegation(secret_subagent(ran)))
        result = component.run(messages=[HaystackChatMessage.from_user("x")], task="send")
        assert subagent_response(result["messages"]) == str(UNGUARDABLE)
        assert ran == []

    def test_a_sync_delegation_without_oversight_runs(self):
        from django_ai_sdk.agents.subagent import UNGUARDABLE, subagent_response

        ran: list[str] = []
        sub = secret_subagent(ran)
        sub.oversight = False
        component = asyncio.run(delegation(sub))
        result = component.run(messages=[HaystackChatMessage.from_user("x")], task="send")
        assert subagent_response(result["messages"]) != str(UNGUARDABLE)
        assert ran == [SECRET]

    def test_a_sync_delegation_under_the_same_policy_joins(self):
        from django_ai_sdk.agents.subagent import subagent_response

        ran: list[str] = []
        guard = asyncio.run(start_guard(make_agent([], None), channel="chat", input="x"))
        component = asyncio.run(delegation(secret_subagent(ran, "done")))
        with guarding(guard):
            result = component.run(messages=[HaystackChatMessage.from_user("x")], task="send")
        assert subagent_response(result["messages"]) == "done"

    def test_a_sync_delegation_chooses_once(self):
        from django_ai_sdk.oversight import plugin

        ran: list[str] = []
        guard = asyncio.run(start_guard(make_agent([], None), channel="chat", input="x"))
        component = asyncio.run(delegation(secret_subagent(ran, "done")))
        with (
            patch.object(
                plugin, "overrides_get_oversight", wraps=plugin.overrides_get_oversight
            ) as chooses,
            guarding(guard),
        ):
            component.run(messages=[HaystackChatMessage.from_user("x")], task="send")
        assert chooses.call_count == 1

    def test_a_sync_check_keeps_the_policy_already_chosen(self):
        from django_ai_sdk.oversight import plugin
        from django_ai_sdk.oversight.agents import ChosenPolicy
        from django_ai_sdk.oversight.guard.request import TurnRequest
        from django_ai_sdk.oversight.plugin import needs_own_turn_sync

        sub = secret_subagent([])()
        with patch.object(
            plugin, "overrides_get_oversight", wraps=plugin.overrides_get_oversight
        ) as chooses:
            assert needs_own_turn_sync(TurnRequest(agent=sub))
            assert not needs_own_turn_sync(TurnRequest(agent=sub, chosen_policy=ChosenPolicy()))
            assert needs_own_turn_sync(
                TurnRequest(agent=sub, chosen_policy=ChosenPolicy(error="policy could not be chosen"))
            )
        assert chooses.call_count == 1

    def test_a_sync_delegation_whose_policy_only_a_hook_can_tell_is_refused(self):
        from django_ai_sdk.agents.subagent import UNGUARDABLE, subagent_response

        ran: list[str] = []
        sub = secret_subagent(ran)
        sub.oversight = False
        sub.get_oversight = lambda self, **kw: GuardPolicy
        component = asyncio.run(delegation(sub))
        result = component.run(messages=[HaystackChatMessage.from_user("x")], task="send")
        assert subagent_response(result["messages"]) == str(UNGUARDABLE)
        assert ran == []
