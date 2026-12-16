from __future__ import annotations

from typing import Any

import pytest
from django_ai_sdk.agents.tool_agent import ToolAgent, default_hooks
from haystack.components.generators.chat import MockChatGenerator
from haystack.dataclasses import ChatMessage, ToolCall
from haystack.hooks.backup_answer import BackupAnswerHook
from haystack.hooks.budget import StepBudgetReminderHook, TokenBudgetHook, ToolBudgetHook
from haystack.tools import Tool

pytestmark = pytest.mark.filterwarnings("ignore::haystack.utils.experimental.ExperimentalWarning")


def _weather_tool() -> Tool:
    return Tool(
        name="get_weather",
        description="Get the weather for a city",
        parameters={
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
        function=lambda city: f"{city}: sunny",
    )


def _weather_call(city: str, call_id: str, **meta: Any) -> ChatMessage:
    return ChatMessage.from_assistant(
        tool_calls=[ToolCall(tool_name="get_weather", arguments={"city": city}, id=call_id)],
        meta=meta,
    )


class BudgetedAgent:
    max_tool_calls: int | None = None
    max_agent_steps = 10
    tool_budgets: dict[str, int] = {}
    max_total_tokens: int | None = None
    remind_within_steps: int | None = None
    backup_answer = False
    required_tools: list[str] = []
    backup_reply = "Best effort: sunny."

    def __init__(self, **attrs: Any) -> None:
        for name, value in attrs.items():
            setattr(self, name, value)

    def get_llm(self) -> MockChatGenerator:
        return MockChatGenerator(responses=[self.backup_reply])


def _keeps_calling_tools(messages: list[ChatMessage], tools: Any) -> ChatMessage | str:
    return _weather_call("x", f"c{len(messages)}") if tools else "Sunny in a."


def _run(agent: BudgetedAgent, responses: Any) -> dict[str, Any]:
    generator = (
        MockChatGenerator(response_fn=responses)
        if callable(responses)
        else MockChatGenerator(responses=responses)
    )
    haystack_agent = ToolAgent.build_agent(
        generator,
        [_weather_tool()],
        "be concise",
        max_agent_steps=agent.max_agent_steps,
        hooks=default_hooks(agent),
    )
    return haystack_agent.run(messages=[ChatMessage.from_user("weather?")])


class TestDefaults:
    def test_budget_hooks_are_off_by_default(self):
        hooks = default_hooks(BudgetedAgent())
        added = [h for items in hooks.values() for h in items]
        budget_types = (ToolBudgetHook, TokenBudgetHook, StepBudgetReminderHook, BackupAnswerHook)
        assert not any(isinstance(h, budget_types) for h in added)

    def test_the_token_budget_falls_back_to_the_setting(self, settings):
        settings.AI_SDK_MAX_TOTAL_TOKENS = 500
        hooks = default_hooks(BudgetedAgent())
        assert [
            h.max_total_tokens for h in hooks["before_llm"] if isinstance(h, TokenBudgetHook)
        ] == [500]


class TestToolBudgets:
    def test_the_tool_call_cap_stops_tools_and_still_answers(self):
        result = _run(BudgetedAgent(max_tool_calls=1), _keeps_calling_tools)
        assert result["tool_call_counts"]["get_weather"] == 1
        assert result["last_message"].text == "Sunny in a."

    def test_a_per_tool_budget_rejects_calls_over_it(self):
        result = _run(
            BudgetedAgent(tool_budgets={"get_weather": 1}),
            [
                _weather_call("a", "c1"),
                _weather_call("b", "c2"),
                ChatMessage.from_assistant("Sunny in a."),
            ],
        )
        rejected = [
            m.tool_call_result
            for m in result["messages"]
            if m.tool_call_result and m.tool_call_result.error
        ]
        assert result["tool_call_counts"]["get_weather"] == 1
        assert [r.origin.id for r in rejected] == ["c2"]
        assert "used up" in rejected[0].result
        assert result["last_message"].text == "Sunny in a."


class TestStepReminder:
    def test_the_model_is_told_how_many_steps_are_left(self):
        result = _run(
            BudgetedAgent(max_agent_steps=3, remind_within_steps=2),
            [
                _weather_call("a", "c1"),
                _weather_call("b", "c2"),
                ChatMessage.from_assistant("Sunny."),
            ],
        )
        reminders = [m.text for m in result["messages"] if m.meta.get("system_reminder")]
        assert len(reminders) == 2
        assert "2 of 3 steps remaining" in reminders[0]
        assert "last step of 3" in reminders[1]


class TestTokenBudget:
    def test_the_token_budget_stops_the_run(self):
        result = _run(
            BudgetedAgent(max_total_tokens=100),
            [
                _weather_call("a", "c1", usage={"prompt_tokens": 90, "completion_tokens": 30}),
                ChatMessage.from_assistant("never reached"),
            ],
        )
        assert result["exit_reason"] == "token_budget_exceeded"
        assert result["last_message"].text != "never reached"


class TestBackupAnswer:
    def test_a_run_that_hits_the_step_cap_still_answers(self):
        result = _run(
            BudgetedAgent(max_agent_steps=1, backup_answer=True),
            [_weather_call("a", "c1"), _weather_call("b", "c2")],
        )
        assert result["exit_reason"] == "max_agent_steps"
        assert result["last_message"].text == "Best effort: sunny."

    def test_a_run_stopped_by_the_token_budget_still_answers(self):
        result = _run(
            BudgetedAgent(max_total_tokens=100, backup_answer=True),
            [
                _weather_call("a", "c1", usage={"total_tokens": 150}),
                ChatMessage.from_assistant("never"),
            ],
        )
        assert result["exit_reason"] == "token_budget_exceeded"
        assert result["last_message"].text == "Best effort: sunny."

    def test_no_backup_answer_without_the_option(self):
        result = _run(BudgetedAgent(max_agent_steps=1), [_weather_call("a", "c1")])
        assert result["exit_reason"] == "max_agent_steps"
        assert result["last_message"].text is None
