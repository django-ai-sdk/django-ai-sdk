from __future__ import annotations

import inspect
from typing import Any
from unittest.mock import patch

import pytest
from django.core.exceptions import ImproperlyConfigured
from django.test import override_settings
from django_ai_sdk.oversight.guard.notices import unchecked_message
from django_ai_sdk.agents.base import Agent
from django_ai_sdk.common import ChatMessage
from django_ai_sdk.errors import Blocked
from django_ai_sdk.oversight import (
    Block,
)
from django_ai_sdk.oversight import open_turn
from django_ai_sdk.oversight.types import ToolCall
from django_ai_sdk.permissions import AllowAll

from tests.oversight.helpers import (
    INJECTION,
    GuardPolicy,
    RunPolicy,
    Storage,
    a_thread,
    agent_with,
    chat_turns,
    fail_closed_mode,
    closed_turn,
    log_lines,
    make_agent,
    fail_open_mode,
)


def _guarded_runtime_class() -> type:
    from django_ai_sdk.agents.runtime import RuntimeAgent

    return type("GuardedRuntimeAgent", (RuntimeAgent,), {"oversight": GuardPolicy})


@pytest.mark.django_db(transaction=True)
class TestOpeningATurn:
    async def test_an_unknown_policy_blocks_by_default_and_is_recorded(self):
        agent = make_agent([], None, policy="")
        with log_lines() as lines, override_settings(AI_SDK_OVERSIGHT={"DEFAULT_POLICY": "fx-no-such-policy"}):
            async with open_turn(agent, channel="api", input="hello") as opened:
                guard = opened.guard
                gate = await guard.gate()
                assert gate.blocked and gate.message == unchecked_message()
                assert (await guard.tool_call(ToolCall(id="1", name="x"))) is not None
                assert (await guard.finish("an answer")).blocked
                turn = await closed_turn(guard)
        assert turn.outcome == "blocked"
        assert turn.policy == "fx-no-such-policy"
        assert turn.error == "policy could not be loaded"
        assert any("blocks" in line and "fx-no-such-policy" not in str(gate.message) for line in lines)

    async def test_an_unknown_policy_runs_unguarded_when_open_and_logs(self):
        agent = make_agent([], None, policy="")
        with log_lines() as lines, fail_open_mode(DEFAULT_POLICY="fx-no-such-policy"):
            async with open_turn(agent, channel="api", input="hello") as opened:
                assert opened.guard is None
        assert any("unguarded" in line for line in lines)

    async def test_a_raising_get_oversight_follows_the_fail_mode(self):
        agent = make_agent([], None)

        async def get_oversight(*, channel, user):
            raise RuntimeError("no database")

        agent.get_oversight = get_oversight
        with fail_open_mode():
            async with open_turn(agent, channel="api", input="x") as opened:
                assert opened.guard is None
        with fail_closed_mode():
            async with open_turn(agent, channel="api", input="x") as opened:
                assert (await opened.guard.gate()).blocked
                turn = await closed_turn(opened.guard)
        assert (turn.outcome, turn.error) == ("blocked", "policy could not be chosen")

    @pytest.mark.parametrize("returned", ["", "test-guard"])
    async def test_get_oversight_returning_a_name_is_refused(self, returned):
        agent = make_agent([], None)

        async def get_oversight(*, channel, user):
            return returned

        agent.get_oversight = get_oversight
        with fail_closed_mode():
            async with open_turn(agent, channel="api", input="x") as opened:
                assert (await opened.guard.gate()).blocked


@pytest.mark.usefixtures("no_reflect_queue")
@pytest.mark.django_db(transaction=True)
class TestGetOversight:
    async def test_the_hook_may_read_the_database(self):
        async def choose(self, *, channel="", user=None, **kwargs):
            from django.contrib.auth import get_user_model

            await get_user_model().objects.acount()
            return RunPolicy

        agent, model = agent_with("Sure.", policy=None, get_oversight=choose)
        with pytest.raises(Blocked):
            await agent.run([ChatMessage(role="user", content=INJECTION)])
        assert not model.asked

    async def test_a_run_without_a_channel_chooses_and_records_the_default_one(self):
        from django_ai_sdk.oversight.models import Turn

        seen = []

        async def choose(self, *, channel=None, user=None, **kwargs):
            seen.append(channel)
            return RunPolicy

        agent, _ = agent_with("Sure.", policy=None, get_oversight=choose)
        with pytest.raises(Blocked) as refused:
            await agent.run([ChatMessage(role="user", content=INJECTION)])
        turn = await Turn.objects.aget(id=refused.value.turn_id)
        assert (set(seen), turn.channel) == ({"default"}, "default")

    async def test_a_run_on_a_stored_thread_chooses_once(self):
        from tests.factories.db import UserFactory

        seen = []

        async def choose(self, *, channel=None, user=None, **kwargs):
            seen.append(channel)
            return RunPolicy

        user = await UserFactory.acreate()
        thread = await a_thread(user)
        agent, _ = agent_with("Sure.", policy=None, get_oversight=choose)
        with pytest.raises(Blocked):
            await agent.run(
                [ChatMessage(role="user", content=INJECTION)], thread_id=str(thread.id), user=user
            )
        assert seen == ["default"]

    async def test_a_chat_on_a_stored_thread_chooses_once(self):
        from tests.factories.db import UserFactory

        seen = []

        async def choose(*, channel=None, user=None, **kwargs):
            seen.append(channel)
            return RunPolicy

        user = await UserFactory.acreate()
        thread = await a_thread(user)
        agent = make_agent(["Fine."], Storage())
        agent.get_oversight = choose
        await chat_turns(agent, [("user", "hi")], thread_id=str(thread.id), user=user)
        assert seen == ["chat"]

    async def test_a_chat_through_an_adapter_that_is_not_a_stream_chooses_once(self):
        from django_ai_sdk.events import MessageStartEvent, StreamEndEvent, TextChunkEvent
        from django_ai_sdk.oversight.models import Turn

        from tests.factories.db import UserFactory

        class Plain:
            model = instructions = suggestion_generator = None

            async def stream(self, messages):
                yield MessageStartEvent(message_id="m")
                yield TextChunkEvent(content="Plain answer.")
                yield StreamEndEvent()

        async def plain(thread_id=None, user=None):
            return Plain()

        seen = []

        async def choose(*, channel=None, user=None, **kwargs):
            seen.append(channel)
            return RunPolicy

        user = await UserFactory.acreate()
        thread = await a_thread(user)
        agent = make_agent([], Storage())
        agent.get_pipeline_adapter = plain
        agent.get_oversight = choose
        await chat_turns(agent, [("user", "hi")], thread_id=str(thread.id), user=user)
        assert seen == ["chat"]
        assert "adapter cannot be guarded" in (await Turn.objects.aget()).error

    def test_the_old_name_is_gone(self):
        assert not hasattr(Agent, "get_oversight_policy")
        assert inspect.iscoroutinefunction(Agent.get_oversight)


@pytest.mark.usefixtures("no_reflect_queue")
class TestOversightValue:
    @pytest.mark.parametrize("value", [RunPolicy(), True, 3])
    def test_anything_else_fails_when_the_class_is_defined(self, value: Any):
        with pytest.raises(ImproperlyConfigured, match="oversight must be"):
            type("Wrong", (Agent,), {"_skip_auto_register": True, "oversight": value})

    @pytest.mark.parametrize("value", ["test-guard", ""])
    def test_a_name_is_refused_when_the_class_is_defined(self, value: Any):
        with pytest.raises(TypeError, match="takes a Policy subclass"):
            type("Wrong", (Agent,), {"_skip_auto_register": True, "oversight": value})

    @pytest.mark.parametrize("value", [RunPolicy, False, None])
    def test_what_names_a_policy_is_accepted(self, value: Any):
        type("Right", (Agent,), {"_skip_auto_register": True, "oversight": value})

    def test_the_check_reports_a_value_set_later_instead_of_crashing(self):
        from django_ai_sdk.oversight.checks import agent_checks

        cls = type("Later", (Agent,), {"_skip_auto_register": True, "permissions": [AllowAll]})
        cls.oversight = RunPolicy()
        with patch("django_ai_sdk.agents.registry.registry.all", lambda: {"a": cls()}):
            found = agent_checks()
        assert [m.id for m in found] == ["ai_sdk.oversight.E011"]


@pytest.mark.usefixtures("no_reflect_queue")
@pytest.mark.django_db(transaction=True)
class TestRuntimeAgents:
    async def test_without_an_assignment_the_base_class_policy_applies(self):
        from django_ai_sdk.agents.models import AgentSettings

        row = await AgentSettings.objects.acreate(name="mine", slug="mine", model="m")
        async with open_turn(_guarded_runtime_class()(row), channel="chat", input="x") as opened:
            guard = opened.guard
            assert guard is not None and guard.policy is not None
            assert guard.policy.name == "test-guard"

    async def test_then_the_default_policy(self):
        from django_ai_sdk.agents.models import AgentSettings
        from django_ai_sdk.agents.runtime import RuntimeAgent

        row = await AgentSettings.objects.acreate(name="mine", slug="mine", model="m")
        with override_settings(AI_SDK_OVERSIGHT={"DEFAULT_POLICY": "test-guard"}):
            async with open_turn(RuntimeAgent(row), channel="chat", input="x") as opened:
                assert opened.guard is not None and opened.guard.active


@pytest.mark.usefixtures("no_reflect_queue")
class TestDeclaredPolicy:
    def _agent(self, oversight: Any) -> Agent:
        cls = type("Declares", (Agent,), {"_skip_auto_register": True, "oversight": oversight})
        return cls()

    async def test_it_names_the_policy_the_agent_declares(self):
        from django_ai_sdk.oversight.agents import declared_policy

        assert await declared_policy(self._agent(RunPolicy)) == "test-run"

    async def test_none_falls_back_to_the_default_policy_and_false_to_none(self):
        from django_ai_sdk.oversight.agents import declared_policy

        with override_settings(AI_SDK_OVERSIGHT={"DEFAULT_POLICY": "test-guard"}):
            assert await declared_policy(self._agent(None)) == "test-guard"
            assert await declared_policy(self._agent(False)) == ""
