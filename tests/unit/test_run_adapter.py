from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from haystack import component
from haystack.dataclasses import ChatMessage as HaystackChatMessage
from pydantic import BaseModel, ValidationError

from django_ai_sdk.adapters.base import Run
from django_ai_sdk.common import ChatMessage


@component
class Scripted:
    def __init__(self, reply: str | HaystackChatMessage) -> None:
        self.reply = reply if isinstance(reply, HaystackChatMessage) else HaystackChatMessage.from_assistant(reply)
        self.calls = 0

    @component.output_types(replies=list[HaystackChatMessage])
    def run(self, messages: list[HaystackChatMessage], generation_kwargs: dict[str, Any] | None = None) -> dict:
        self.calls += 1
        return {"replies": [self.reply]}

    @component.output_types(replies=list[HaystackChatMessage])
    async def run_async(
        self, messages: list[HaystackChatMessage], generation_kwargs: dict[str, Any] | None = None
    ) -> dict:
        return self.run(messages, generation_kwargs)


def user_message(text="Hello"):
    return ChatMessage(id="1", role="user", content=text)


@component
class Sequenced:
    def __init__(self, replies: list[str | HaystackChatMessage]) -> None:
        self.replies = [
            reply if isinstance(reply, HaystackChatMessage) else HaystackChatMessage.from_assistant(reply)
            for reply in replies
        ]
        self.generation_kwargs: list[dict[str, Any] | None] = []

    @component.output_types(replies=list[HaystackChatMessage])
    def run(
        self,
        messages: list[HaystackChatMessage],
        generation_kwargs: dict[str, Any] | None = None,
        tools: Any = None,
    ) -> dict:
        self.generation_kwargs.append(generation_kwargs)
        return {"replies": [self.replies[len(self.generation_kwargs) - 1]]}

    @component.output_types(replies=list[HaystackChatMessage])
    async def run_async(
        self,
        messages: list[HaystackChatMessage],
        generation_kwargs: dict[str, Any] | None = None,
        tools: Any = None,
    ) -> dict:
        return self.run(messages, generation_kwargs, tools)


class Answer(BaseModel):
    value: str


def lookup_call() -> HaystackChatMessage:
    from haystack.dataclasses import ToolCall

    return HaystackChatMessage.from_assistant(
        tool_calls=[ToolCall(tool_name="lookup", arguments={"key": "x"}, id="call-1")]
    )


def lookup_tool(looked_up: list[str]) -> Any:
    from haystack.tools import Tool

    def lookup(key: str) -> str:
        looked_up.append(key)
        return key

    return Tool(
        name="lookup",
        description="Look a key up.",
        parameters={"type": "object", "properties": {"key": {"type": "string"}}, "required": ["key"]},
        function=lookup,
    )


async def run_shaped_agent(generator: Any, tool: Any, max_agent_steps: int = 6) -> Any:
    from django_ai_sdk import Agent

    steps = max_agent_steps

    class ShapedAgent(Agent):
        abstract = True
        name = "Shaped"
        model = "gpt-4o-mini"
        response_format = Answer
        max_agent_steps = steps

        async def get_run_adapter(self, thread_id=None, user=None):
            return Run(generator=generator)

    with patch.object(ShapedAgent, "get_tools", AsyncMock(return_value=[tool])):
        return await ShapedAgent().run([user_message()], tools=True)


class TestWithoutTools:
    async def test_a_bare_completion_is_unchanged(self):
        generator = Scripted("hi there")

        run = Run(generator=generator)
        result = await run.run([user_message()])

        assert result == "hi there"
        assert generator.calls == 1

    async def test_structured_output_is_unchanged(self):
        class Out(BaseModel):
            value: str

        generator = Scripted('{"value": "x"}')

        run = Run(generator=generator)
        result = await run.run([user_message()], response_format=Out)

        assert result == Out(value="x")

    async def test_a_structured_call_without_reply_text_raises(self):
        from django_ai_sdk.errors import EmptyStructuredReplyError, ErrorCode

        class Out(BaseModel):
            value: str

        reply = HaystackChatMessage.from_assistant(None, meta={"finish_reason": "length"})
        generator = Scripted(reply)

        with pytest.raises(EmptyStructuredReplyError) as raised:
            await Run(generator=generator).run([user_message()], response_format=Out)
        assert raised.value.finish_reason == "length"
        assert raised.value.code == ErrorCode.UNKNOWN

    async def test_a_filtered_structured_reply_is_content_filtered(self):
        from django_ai_sdk.errors import EmptyStructuredReplyError, ErrorCode

        class Out(BaseModel):
            value: str

        reply = HaystackChatMessage.from_assistant(None, meta={"finish_reason": "content_filter"})

        with pytest.raises(EmptyStructuredReplyError) as raised:
            await Run(generator=Scripted(reply)).run([user_message()], response_format=Out)
        assert raised.value.code == ErrorCode.CONTENT_FILTERED

    async def test_a_reply_that_does_not_fit_gets_corrected(self):
        from haystack.components.generators.chat import MockChatGenerator

        class Out(BaseModel):
            value: str

        generator = MockChatGenerator(responses=["not json", '```json\n{"value": "x"}\n```'])

        assert await Run(generator=generator).run([user_message()], response_format=Out) == Out(value="x")

    async def test_a_reply_that_never_fits_raises_after_two_corrections(self):
        class Out(BaseModel):
            value: str

        generator = Scripted('{"other": 1}')

        with pytest.raises(ValidationError):
            await Run(generator=generator).run([user_message()], response_format=Out)
        assert generator.calls == 3

    async def test_no_correction_turns_means_a_single_call(self):
        class Out(BaseModel):
            value: str

        generator = Scripted('{"other": 1}')

        with pytest.raises(ValidationError):
            await Run(generator=generator).run(
                [user_message()], response_format=Out, structured_output_retries=0
            )
        assert generator.calls == 1

    async def test_the_callers_turn_request_is_left_alone(self):
        from django_ai_sdk.oversight.guard.request import TurnRequest

        class Out(BaseModel):
            value: str

        request = TurnRequest(oversight=False)

        await Run(generator=Scripted('{"value": "x"}')).run(
            [user_message()], response_format=Out, request=request
        )

        assert request.read_answer is None

    @pytest.mark.usefixtures("installs_as_is")
    async def test_a_withheld_native_schema_stays_out_of_the_generator(self):
        from django_ai_sdk.adapters.run import withhold_native_schema

        class Out(BaseModel):
            value: str

        generator = MagicMock(close_async=AsyncMock())
        fake_agent = MagicMock()
        fake_agent.run_async = AsyncMock(
            return_value={"messages": [], "structured_output": {"value": "x"}}
        )

        with (
            patch("django_ai_sdk.adapters.run.Agent", return_value=fake_agent) as agent_cls,
            withhold_native_schema(),
        ):
            result = await Run(generator=generator).run([user_message()], response_format=Out)

        assert result == Out(value="x")
        assert "generation_kwargs" not in fake_agent.run_async.call_args.kwargs
        assert agent_cls.call_args.kwargs["state_schema"] == {"structured_output": {"type": dict}}
        (hook,) = agent_cls.call_args.kwargs["hooks"]["on_exit"]
        assert hook.schema is Out


@pytest.mark.django_db(transaction=True)
class TestAgentRunToolsDefault:
    async def test_a_plain_call_does_not_resolve_tools_by_default(self):
        from uuid import uuid4

        from django_ai_sdk.agents.models import AgentSettings
        from django_ai_sdk.agents.runtime import RuntimeAgent

        config = AgentSettings(name="Titler", slug=str(uuid4()), agent="test")
        await config.asave()
        agent = RuntimeAgent(config)

        generator = Scripted("A Title")

        with (
            patch.object(RuntimeAgent, "get_tools", AsyncMock(return_value=[MagicMock()])) as tools,
            patch.object(RuntimeAgent, "get_llm", return_value=generator),
        ):
            result = await agent.run([user_message("hi")], response_format=None)

        assert result == "A Title"
        tools.assert_not_awaited()

    async def test_tools_true_resolves_and_runs_them_via_the_real_agent_builder(
        self, installs_as_is
    ):
        from uuid import uuid4

        from django_ai_sdk.agents.models import AgentSettings
        from django_ai_sdk.agents.runtime import RuntimeAgent

        config = AgentSettings(name="Actor", slug=str(uuid4()), agent="test")
        await config.asave()
        agent = RuntimeAgent(config)

        generator = MagicMock(close_async=AsyncMock())
        fake_agent = MagicMock()
        fake_agent.run_async = AsyncMock(
            return_value={"messages": [HaystackChatMessage.from_assistant("done")]}
        )
        tool = MagicMock()
        fake_agent.tools = [tool]

        with (
            patch.object(RuntimeAgent, "get_tools", AsyncMock(return_value=[tool])) as tools,
            patch.object(RuntimeAgent, "get_llm", return_value=generator),
            patch(
                "django_ai_sdk.adapters.run.Agent", return_value=fake_agent
            ) as agent_cls,
        ):
            result = await agent.run([user_message("do it")], response_format=None, tools=True)

        assert result == "done"
        tools.assert_awaited_once()
        assert agent_cls.call_args.kwargs["tools"] == [tool]
        installs_as_is.assert_called_once_with(fake_agent)
        assert agent_cls.call_args.kwargs["max_agent_steps"] == 6
        budget = [
            h
            for h in agent_cls.call_args.kwargs["hooks"]["before_tool"]
            if type(h).__name__ == "ToolCallBudgetHook"
        ]
        assert len(budget) == 1
        assert budget[0].max_tool_calls == 6

    @pytest.mark.usefixtures("installs_as_is")
    async def test_a_non_default_max_agent_steps_is_honored(self):
        from django_ai_sdk import Agent
        from django_ai_sdk.adapters.base import Run

        generator = MagicMock(close_async=AsyncMock())

        class TightAgent(Agent):
            name = "Tight"
            model = "gpt-4o-mini"
            max_agent_steps = 3
            max_tool_calls = None

            async def get_run_adapter(self, thread_id=None, user=None):
                return Run(generator=generator)

            async def get_pipeline_adapter(self, thread_id=None, user=None):
                raise NotImplementedError

        agent = TightAgent()
        fake_agent = MagicMock()
        fake_agent.run_async = AsyncMock(return_value={"messages": []})

        with (
            patch.object(TightAgent, "get_tools", AsyncMock(return_value=[MagicMock()])),
            patch(
                "django_ai_sdk.adapters.run.Agent", return_value=fake_agent
            ) as agent_cls,
        ):
            await agent.run([user_message("hi")], response_format=None, tools=True)

        assert agent_cls.call_args.kwargs["max_agent_steps"] == 3
        hooks = agent_cls.call_args.kwargs["hooks"]["before_tool"]
        assert all(type(h).__name__ != "ToolCallBudgetHook" for h in hooks)


@pytest.mark.django_db(transaction=True)
class TestToolsWithResponseFormat:
    async def test_a_tool_runs_before_the_structured_result_comes_back(self):
        generator = Sequenced([lookup_call(), '{"value": "x"}'])
        looked_up: list[str] = []

        result = await run_shaped_agent(generator, lookup_tool(looked_up))

        assert result == Answer(value="x")
        assert looked_up == ["x"]
        assert generator.generation_kwargs[-1] == {"response_format": Answer}

    async def test_a_withheld_native_schema_still_gives_the_structured_result(self):
        from django_ai_sdk.adapters.run import withhold_native_schema

        generator = Sequenced([lookup_call(), '{"value": "x"}'])
        looked_up: list[str] = []

        with withhold_native_schema():
            result = await run_shaped_agent(generator, lookup_tool(looked_up))

        assert result == Answer(value="x")
        assert looked_up == ["x"]
        assert all(not kwargs for kwargs in generator.generation_kwargs)

    async def test_running_out_of_steps_on_a_tool_call_raises_an_empty_structured_reply(self):
        from django_ai_sdk.errors import EmptyStructuredReplyError

        generator = Sequenced([lookup_call(), lookup_call()])
        looked_up: list[str] = []

        with pytest.raises(EmptyStructuredReplyError) as raised:
            await run_shaped_agent(generator, lookup_tool(looked_up), max_agent_steps=2)
        assert raised.value.finish_reason is None
        assert looked_up == ["x", "x"]

    async def test_corrections_count_toward_max_agent_steps(self):
        generator = Sequenced([lookup_call(), '{"other": 1}', '{"other": 2}', '{"value": "x"}'])

        with pytest.raises(ValidationError):
            await run_shaped_agent(generator, lookup_tool([]), max_agent_steps=3)
        assert len(generator.generation_kwargs) == 3

    async def test_response_format_none_lets_tools_run_on_a_shaped_agent(self):
        from django_ai_sdk import Agent

        class Out(BaseModel):
            value: str

        generator = Scripted("plain")

        class ShapedAgent(Agent):
            abstract = True
            name = "Shaped"
            model = "gpt-4o-mini"
            response_format = Out

            async def get_run_adapter(self, thread_id=None, user=None):
                return Run(generator=generator)

        with patch.object(ShapedAgent, "get_tools", AsyncMock(return_value=[])) as tools:
            result = await ShapedAgent().run([user_message()], response_format=None, tools=True)

        assert result == "plain"
        tools.assert_awaited_once()

    async def test_a_response_format_without_tools_skips_tool_resolution(self):
        from uuid import uuid4

        from django_ai_sdk.agents.models import AgentSettings
        from django_ai_sdk.agents.runtime import RuntimeAgent

        class Out(BaseModel):
            value: str

        config = AgentSettings(name="Structured", slug=str(uuid4()), agent="test")
        await config.asave()
        agent = RuntimeAgent(config)

        with (
            patch.object(RuntimeAgent, "get_tools", AsyncMock(return_value=[MagicMock()])) as tools,
            patch.object(RuntimeAgent, "get_llm", return_value=Scripted('{"value": "x"}')),
        ):
            result = await agent.run([user_message()], response_format=Out)

        assert result == Out(value="x")
        tools.assert_not_awaited()


@pytest.mark.django_db(transaction=True)
class TestAgentRunAdapterType:
    async def test_an_adapter_that_is_no_run_is_refused(self):
        from uuid import uuid4

        from django_ai_sdk.agents.models import AgentSettings
        from django_ai_sdk.agents.runtime import RuntimeAgent

        config = AgentSettings(name="Bare", slug=str(uuid4()), agent="test")
        await config.asave()
        agent = RuntimeAgent(config)

        bare = MagicMock(spec=["run"])
        bare.run = AsyncMock(return_value="fine")

        with (
            patch.object(RuntimeAgent, "get_run_adapter", AsyncMock(return_value=bare)),
            pytest.raises(TypeError, match="must return a Run"),
        ):
            await agent.run([user_message()])
        bare.run.assert_not_called()


class TestDefaultRunAdapter:
    async def test_an_agent_runs_on_its_own_generator_without_overriding_get_run_adapter(self):
        from haystack.components.generators.chat import MockChatGenerator

        from django_ai_sdk.agents.base import Agent
        from django_ai_sdk.permissions import AllowAll

        generator = MockChatGenerator(responses=[HaystackChatMessage.from_assistant("Hi.")])
        made = []

        def factory(**kwargs):
            made.append(kwargs)
            return generator

        class Plain(Agent):
            _skip_auto_register = True
            permissions = [AllowAll]
            name = "plain"
            model = "some-model"
            oversight = False
            llm = staticmethod(factory)

        adapter = await Plain().get_run_adapter()
        assert isinstance(adapter, Run) and adapter.generator is generator
        assert made == [{"model": "some-model"}]
        assert await Plain().run([user_message()]) == "Hi."

    async def test_an_agent_sets_how_often_a_structured_reply_is_corrected(self):
        from django_ai_sdk.agents.base import Agent
        from django_ai_sdk.permissions import AllowAll

        class Out(BaseModel):
            value: str

        generator = Scripted('{"other": 1}')

        class FailFast(Agent):
            _skip_auto_register = True
            permissions = [AllowAll]
            name = "fail-fast"
            model = "some-model"
            oversight = False
            structured_output_retries = 0
            llm = staticmethod(lambda **kwargs: generator)

        with pytest.raises(ValidationError):
            await FailFast().run([user_message()], response_format=Out)
        assert generator.calls == 1
