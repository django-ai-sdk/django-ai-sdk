from __future__ import annotations

import pytest

from django_ai_sdk.agents import Agent
from django_ai_sdk.common import ChatMessage
from django_ai_sdk.permissions import AllowAll
from django_ai_sdk.testing import FakeLLM


class Plain(Agent):
    _skip_auto_register = True
    permissions = [AllowAll]
    name = "plain"
    model = "fake"
    title_generation = False
    instructions = "You help with orders."


class PerUser(Plain):
    name = "per-user"
    seen: list[tuple[str, object]] = []

    async def get_turn_instructions(self, thread_id="", user=None) -> str:
        self.seen.append((thread_id, user))
        return "  The customer is on the gold plan.\n"


def on(agent_cls: type[Agent], fake: FakeLLM) -> Agent:
    return type(agent_cls.__name__, (agent_cls,), {"llm": fake})()


def system_text(fake: FakeLLM) -> str:
    return next(m.text for m in fake.calls[-1] if m.is_from("system"))


def ask(text: str) -> list[ChatMessage]:
    return [ChatMessage(role="user", content=text)]


class TestTurnPrompt:
    async def test_without_turn_instructions_it_is_the_system_prompt(self):
        agent = Plain()

        assert await agent.get_turn_prompt() == agent.get_system_prompt()

    async def test_turn_instructions_follow_the_system_prompt_after_a_blank_line(self):
        assert await PerUser().get_turn_prompt("t1") == (
            "You help with orders.\n\nThe customer is on the gold plan."
        )

    async def test_with_an_empty_system_prompt_only_the_turn_instructions_are_sent(self):
        class NoInstructions(PerUser):
            instructions = ""

        assert await NoInstructions().get_turn_prompt() == "The customer is on the gold plan."

    def test_the_agent_info_keeps_the_static_system_prompt(self):
        assert "gold plan" not in PerUser().get_system_prompt()


@pytest.mark.django_db(transaction=True)
class TestTurnsSendIt:
    async def test_run_sends_the_turn_prompt_for_this_user_and_thread(self):
        fake = FakeLLM("ok")
        PerUser.seen = []

        await on(PerUser, fake).run(ask("hi"), thread_id="t1", user=None)

        assert system_text(fake).endswith("The customer is on the gold plan.")
        assert PerUser.seen == [("t1", None)]

    async def test_an_explicit_system_prompt_still_wins(self):
        fake = FakeLLM("ok")

        await on(PerUser, fake).run(ask("hi"), system_prompt="Only this.")

        assert system_text(fake) == "Only this."

    async def test_the_default_chat_pipeline_sends_it(self):
        from tests.oversight.helpers import chat

        fake = FakeLLM("ok")

        await chat(on(PerUser, fake), "hi")

        assert system_text(fake).endswith("The customer is on the gold plan.")

    async def test_a_subagent_gets_its_own_turn_instructions(self):
        from django_ai_sdk.agents.subagent import build_subagent

        built = await build_subagent(PerUser, thread_id="t2")

        assert built is not None
        haystack_agent, _ = built
        assert haystack_agent.system_prompt.endswith("The customer is on the gold plan.")
