from __future__ import annotations

from functools import partial
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from django.test import override_settings
from haystack import Pipeline, component

from django_ai_sdk.decisions import Decision, DecisionAgent, openai_decisions_router

ROUTER_MODULE = "haystack.components.routers.openai_decisions_text_router"


@component
class Reply:
    def __init__(self, prefix: str) -> None:
        self.prefix = prefix

    @component.output_types(reply=str)
    def run(self, text: str) -> dict[str, str]:
        return {"reply": f"{self.prefix}: {text}"}


@component
class Echo:
    @component.output_types(echo=str)
    def run(self, text: str) -> dict[str, str]:
        return {"echo": text}


class TicketTriage(DecisionAgent):
    instructions = "Which team should handle this ticket?"
    decisions = (
        Decision("refund", "Wants money back", handler=partial(Reply, "refund")),
        Decision("bug", "Something is broken", handler=partial(Reply, "bug")),
        Decision("question", "Asks how something works"),
    )
    min_confidence = 0.5
    low_confidence = partial(Reply, "human")


def decision_response(
    choice: str = "", confidence: float = 0.9, kind: str = "choice"
) -> SimpleNamespace:
    return SimpleNamespace(
        answers=[SimpleNamespace(type=kind, choice=choice, confidence=confidence)]
    )


def mock_client(response: SimpleNamespace) -> MagicMock:
    client = MagicMock()
    client.decisions.create.return_value = response
    return client


@pytest.fixture
def decide(settings):
    settings.OPENAI_API_KEY = "sk-test"
    with patch(f"{ROUTER_MODULE}.OpenAI") as openai:
        yield openai


class TestDecisionAgent:
    def test_runs_the_picked_decisions_handler(self, decide):
        decide.return_value = mock_client(decision_response("refund"))
        result = TicketTriage().run("Please refund my order.")
        assert result.decision == "refund"
        assert result.outputs == {"reply": "refund: Please refund my order."}

    def test_each_agent_builds_its_own_handlers(self, decide):
        decide.return_value = mock_client(decision_response("refund"))
        assert TicketTriage().run("a").decision == TicketTriage().run("b").decision == "refund"

    def test_a_decision_without_handler_returns_no_outputs(self, decide):
        decide.return_value = mock_client(decision_response("question"))
        result = TicketTriage().run("How do I export?")
        assert (result.decision, result.outputs) == ("question", {})

    def test_low_confidence_goes_to_the_fallback(self, decide):
        decide.return_value = mock_client(decision_response("bug", confidence=0.2))
        result = TicketTriage().run("Hmm.")
        assert result.decision == "low_confidence"
        assert result.outputs == {"reply": "human: Hmm."}

    def test_refusal_without_handler(self, decide):
        decide.return_value = mock_client(decision_response(kind="refusal"))
        assert TicketTriage().run("...").decision == "refused"

    def test_sends_labels_descriptions_and_instructions(self, decide):
        client = mock_client(decision_response("bug"))
        decide.return_value = client
        TicketTriage(model="gpt-6-luna").run("It crashes.")
        call = client.decisions.create.call_args.kwargs
        question = call["questions"][0]
        assert call["model"] == "gpt-6-luna"
        assert question["instructions"] == "Which team should handle this ticket?"
        assert question["choices"][0] == {"value": "refund", "description": "Wants money back"}
        assert question["choices"][2] == {
            "value": "question",
            "description": "Asks how something works",
        }

    def test_a_sub_pipeline_handles_a_decision(self, decide):
        decide.return_value = mock_client(decision_response("bug"))
        sub = Pipeline()
        sub.add_component("reply", Reply("pipeline"))
        agent = DecisionAgent(
            [Decision("bug", handler=sub), Decision("other")],
        )
        assert agent.run("Crash").outputs == {"reply": "pipeline: Crash"}

    def test_a_component_class_handles_a_decision(self, decide):
        decide.return_value = mock_client(decision_response("bug"))
        agent = DecisionAgent([Decision("bug", handler=Echo), Decision("other")])
        assert agent.run("Crash").outputs == {"echo": "Crash"}

    def test_connects_to_a_named_input(self, decide):
        decide.return_value = mock_client(decision_response("bug"))
        agent = DecisionAgent(
            [Decision("bug", handler=Reply("named"), input="text"), Decision("other")]
        )
        assert agent.run("Crash").outputs == {"reply": "named: Crash"}

    async def test_run_async(self, decide):
        with patch(f"{ROUTER_MODULE}.AsyncOpenAI") as async_openai:
            client = MagicMock()
            client.decisions.create = AsyncMock(return_value=decision_response("bug"))
            async_openai.return_value = client
            result = await TicketTriage().run_async("It crashes.")
        assert result.outputs == {"reply": "bug: It crashes."}

    def test_low_confidence_handler_needs_min_confidence(self):
        with pytest.raises(ValueError, match="min_confidence"):
            DecisionAgent([Decision("a"), Decision("b")], low_confidence=Reply("x"))


class TestOpenAIDecisionsRouter:
    @override_settings(
        DECISIONS_API_KEY="decisions-key",
        DECISIONS_API_URL="https://decisions.example.com/v1",
        DECISIONS_MODEL="gpt-6-luna",
    )
    def test_reads_decisions_settings(self):
        router = openai_decisions_router(["a", "b"])
        assert router.api_key.resolve_value() == "decisions-key"
        assert router.api_base_url == "https://decisions.example.com/v1"
        assert router.model == "gpt-6-luna"

    @override_settings(DECISIONS_MODEL="decisions-test-model")
    def test_none_model_keeps_setting(self):
        assert openai_decisions_router(["a", "b"], model=None).model == "decisions-test-model"
        agent = DecisionAgent([Decision("a"), Decision("b")])
        assert agent.build_router().model == "decisions-test-model"

    @override_settings(OPENAI_API_KEY="sk-test", OPENAI_API_URL="https://example.test/v1")
    def test_falls_back_to_openai_settings(self):
        router = openai_decisions_router(["a", "b"], model="m")
        assert router.api_key.resolve_value() == "sk-test"
        assert router.api_base_url == "https://example.test/v1"
        assert router.model == "m"
