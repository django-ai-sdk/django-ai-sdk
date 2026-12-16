from __future__ import annotations

from django_ai_sdk.agents import ToolAgent
from django_ai_sdk.agents.base import Agent
from django_ai_sdk.agents.tool_agent import compaction_hooks, default_hooks
from django_ai_sdk.permissions import AllowAll
from django_ai_sdk.testing import FakeLLM
from haystack.dataclasses import ChatMessage, ToolCall
from haystack.hooks.compaction import (
    CompactionHook,
    SummarizationCompactor,
    ToolResultPruningCompactor,
)


class ScriptedGenerator:
    def __init__(self, *replies: ChatMessage) -> None:
        self.replies = list(replies)
        self.sent: list[list[ChatMessage]] = []

    def run(self, messages: list[ChatMessage], tools=None, **kwargs):
        self.sent.append(list(messages))
        return {"replies": [self.replies.pop(0)]}


def make_agent(compaction=None, llm=None) -> Agent:
    class Chatty(Agent):
        _skip_auto_register = True
        permissions = [AllowAll]
        name = "chatty"
        model = "main-model"
        oversight = False

    Chatty.compaction = compaction
    Chatty.llm = staticmethod(llm or FakeLLM("Summary."))
    return Chatty()


def compaction_in(hooks: dict) -> list[CompactionHook]:
    return [h for h in hooks.get("before_llm", []) if isinstance(h, CompactionHook)]


def long_history(turns: int, size: int = 400) -> list[ChatMessage]:
    messages = []
    for index in range(turns):
        messages.append(ChatMessage.from_user(f"question {index} " + "q" * size))
        messages.append(ChatMessage.from_assistant(f"answer {index} " + "a" * size))
    return [*messages, ChatMessage.from_user("and now?")]


def run(agent: Agent, generator: ScriptedGenerator, messages: list[ChatMessage], tools=()):
    haystack_agent = ToolAgent.build_agent(
        generator, list(tools), "be brief", hooks=default_hooks(agent)
    )
    return haystack_agent.run(messages=messages)


class TestCompactionOption:
    def test_off_by_default(self):
        agent = make_agent()
        assert compaction_hooks(agent) == []
        assert compaction_in(default_hooks(agent)) == []

    def test_the_setting_turns_it_on(self, settings):
        settings.AI_SDK_COMPACTION = True
        prune, summarize = compaction_in(default_hooks(make_agent()))
        assert isinstance(prune.compactor, ToolResultPruningCompactor)
        assert isinstance(summarize.compactor, SummarizationCompactor)
        assert (summarize.context_window, summarize.compact_at, summarize.compact_to) == (
            128_000,
            0.7,
            0.4,
        )
        assert summarize.compactor.chat_generator.model == "main-model"

    def test_an_agent_overrides_the_setting(self, settings):
        settings.AI_SDK_COMPACTION = True
        assert compaction_hooks(make_agent(compaction=False)) == []

    def test_a_dict_sets_the_window_and_the_summary_model(self):
        agent = make_agent(
            compaction={"context_window": 32_000, "compact_at": 0.8, "model": "cheap-model"}
        )
        hooks = compaction_hooks(agent)
        assert [(h.context_window, h.compact_at, h.compact_to) for h in hooks] == [
            (32_000, 0.8, 0.4),
            (32_000, 0.8, 0.4),
        ]
        assert hooks[1].compactor.chat_generator.model == "cheap-model"


class TestCompactingAConversation:
    def test_a_long_history_is_summarised_before_it_reaches_the_model(self):
        summarizer = FakeLLM("Summary: they asked twenty questions.")
        agent = make_agent(compaction={"context_window": 4_000}, llm=summarizer)
        generator = ScriptedGenerator(ChatMessage.from_assistant("Done."))
        history = long_history(20)
        stored = list(history)

        run(agent, generator, history)

        [sent] = generator.sent
        assert len(summarizer.calls) >= 1
        assert len(sent) < len(history)
        assert any("context_compaction" in m.meta for m in sent)
        assert sent[-1].text == "and now?"
        assert history == stored

    async def test_a_streamed_turn_is_compacted_too(self):
        summarizer = FakeLLM("Summary: they asked twenty questions.")
        agent = make_agent(compaction={"context_window": 4_000}, llm=summarizer)
        generator = ScriptedGenerator(ChatMessage.from_assistant("Done."))
        haystack_agent = ToolAgent.build_agent(
            generator, [], "be brief", hooks=default_hooks(agent)
        )

        await haystack_agent.run_async(
            messages=long_history(20), streaming_callback=lambda chunk: None
        )

        [sent] = generator.sent
        assert summarizer.calls
        assert any("context_compaction" in m.meta for m in sent)

    def test_a_short_history_is_left_alone(self):
        summarizer = FakeLLM("Summary.")
        agent = make_agent(compaction=True, llm=summarizer)
        generator = ScriptedGenerator(ChatMessage.from_assistant("Done."))

        run(agent, generator, long_history(2))

        assert summarizer.calls == []
        assert len(generator.sent[0]) == 6

    def test_old_bulky_tool_results_are_pruned(self):
        from haystack.tools import Tool

        summarizer = FakeLLM("Summary.")
        agent = make_agent(compaction={"context_window": 3_000}, llm=summarizer)
        generator = ScriptedGenerator(
            ChatMessage.from_assistant(tool_calls=[ToolCall("page", {}, id="c1")]),
            ChatMessage.from_assistant(tool_calls=[ToolCall("page", {}, id="c2")]),
            ChatMessage.from_assistant("Done."),
        )
        page = Tool(
            name="page",
            description="page",
            parameters={"type": "object", "properties": {}},
            function=lambda: "p" * 8_000,
        )

        result = run(agent, generator, [ChatMessage.from_user("read both pages")], tools=[page])

        last_results = [m.tool_call_result for m in generator.sent[-1] if m.tool_call_result]
        assert len(last_results) == 2
        assert len(last_results[0].result) < 1_000
        assert last_results[1].result == "p" * 8_000
        assert summarizer.calls == []
        assert result["messages"][-1].text == "Done."
