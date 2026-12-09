from __future__ import annotations

from unittest.mock import patch

import pytest
from django.test import modify_settings

from django_ai_sdk.agents import Agent
from django_ai_sdk.permissions import AllowAll
from django_ai_sdk.skills import Skill, SkillPack

notes = Skill(name="release-notes", description="Use for release notes.", instructions="Group by type.")
tone = Skill(name="brand-tone", description="Use for customer-facing text.", instructions="Be warm.")


class Plain(Agent):
    _skip_auto_register = True
    permissions = [AllowAll]
    name = "plain"
    model = "fake"
    title_generation = False


class WithSkills(Plain):
    name = "with-skills"
    skills = [SkillPack(name="writing", description="Writing", skills=[tone]), notes]


class TestSkillsWithoutTheApp:
    def ids(self, *agents):
        from django_ai_sdk.checks import check_skills_installed

        registered = {f"a{i}": agent for i, agent in enumerate(agents)}
        with patch("django_ai_sdk.agents.registry.registry.all", return_value=registered):
            return [message.id for message in check_skills_installed()]

    def test_an_agent_with_skills_needs_the_app(self):
        with modify_settings(INSTALLED_APPS={"remove": ["django_ai_sdk.skills"]}):
            assert self.ids(WithSkills(), Plain()) == ["ai_sdk.E030"]

    def test_installed_says_nothing(self):
        assert self.ids(WithSkills()) == []


def by_name(tools):
    return {tool.name: tool for tool in tools}


@pytest.mark.django_db(transaction=True)
class TestAgentSkills:
    async def test_packs_are_unpacked_in_order(self):
        assert await WithSkills().get_skills() == [tone, notes]

    async def test_an_agent_with_skills_gets_the_two_skill_tools_with_its_catalog(self):
        tools = by_name(await WithSkills().get_turn_tools())

        assert {"load_skill", "read_skill_file"} <= set(tools)
        description = tools["load_skill"].description
        assert description.index("- brand-tone:") < description.index("- release-notes:")

    async def test_the_model_can_load_a_skill(self):
        tools = by_name(await WithSkills().get_turn_tools())

        assert "Group by type." in str(tools["load_skill"].invoke(name="release-notes"))

    async def test_an_agent_without_skills_gets_no_skill_tools(self):
        assert not {"load_skill", "read_skill_file"} & set(by_name(await Plain().get_turn_tools()))

    async def test_get_skills_can_vary_per_user(self):
        class PerUser(Plain):
            async def get_skills(self, thread_id="", user=None):
                return [notes] if user == "editor" else []

        assert "load_skill" in by_name(await PerUser().get_turn_tools(user="editor"))
        assert "load_skill" not in by_name(await PerUser().get_turn_tools(user="guest"))


def own_tool(**context):
    from haystack.tools import Tool

    return Tool(
        name="own_tool",
        description="Mine",
        parameters={"type": "object", "properties": {}},
        function=lambda: "ok",
    )


class WithSkillsAndATool(WithSkills):
    tools = [own_tool]


@pytest.mark.django_db
@pytest.mark.parametrize("url", ["/api/agents/any/tools/", "/drf/agents/any/tools/"])
def test_the_tools_endpoint_lists_no_skill_tools_and_loads_no_skills(
    client, django_user_model, monkeypatch, url
):
    from django_ai_sdk.agents.services import AgentService
    from django_ai_sdk.contrib.drf import views as drf_views

    agent = WithSkillsAndATool()

    async def get(agent_id):
        return agent

    async def has_perms(*args, **kwargs):
        return True

    async def get_skills(thread_id="", user=None):
        raise AssertionError("the tools endpoint loaded the skills")

    monkeypatch.setattr(AgentService, "get", get)
    monkeypatch.setattr(AgentService, "has_perms", has_perms)
    monkeypatch.setattr(drf_views, "get_agent", lambda agent_id: agent)
    monkeypatch.setattr(agent, "get_skills", get_skills)
    client.force_login(django_user_model.objects.create_user(email="u@example.com"))

    body = client.get(url).json()

    assert [tool["label"] for tool in body["tools"]] == ["Own Tool"]


def on_fake(agent_cls, fake):
    return type(agent_cls.__name__, (agent_cls,), {"llm": fake})()


def ask(text):
    from django_ai_sdk.common import ChatMessage

    return [ChatMessage(role="user", content=text)]


@pytest.mark.django_db(transaction=True)
class TestSlashLoadsASkill:
    async def test_slash_name_puts_the_skill_before_the_question(self):
        from django_ai_sdk.testing import FakeLLM

        fake = FakeLLM("ok")

        await on_fake(WithSkills, fake).run(ask("/release-notes for 2.4"), tools=True)

        sent = fake.calls[0]
        assert sent[-1].text == "/release-notes for 2.4"
        result = sent[-2].tool_call_result
        assert result is not None and "Group by type." in result.result
        assert sent[-3].tool_calls[0].tool_name == "load_skill"

    async def test_an_unknown_name_passes_through(self):
        from django_ai_sdk.testing import FakeLLM

        fake = FakeLLM("ok")

        await on_fake(WithSkills, fake).run(ask("/no-such-skill please"), tools=True)

        assert not any(m.tool_calls or m.tool_call_result for m in fake.calls[0])

    async def test_a_plain_question_is_untouched(self):
        from django_ai_sdk.testing import FakeLLM

        fake = FakeLLM("ok")

        await on_fake(WithSkills, fake).run(ask("Write release notes"), tools=True)

        assert not any(m.tool_calls or m.tool_call_result for m in fake.calls[0])

    async def test_the_loaded_skill_is_stored_like_a_load_the_model_made(self):
        from django_ai_sdk.conversation.models import Message, Thread
        from django_ai_sdk.storage.db import DbStorageAdapter
        from django_ai_sdk.testing import FakeLLM
        from tests.factories.db import UserFactory
        from tests.oversight.helpers import chat_turns

        class Stored(WithSkills):
            storage_adapter = DbStorageAdapter

        user = await UserFactory.acreate()
        thread = await Thread.objects.acreate(user=user)
        fake = FakeLLM("Here are the notes.")

        await chat_turns(
            on_fake(Stored, fake), [("user", "/release-notes for 2.4")], str(thread.id), user=user
        )

        stored = [m.result async for m in Message.objects.filter(thread=thread).order_by("created_at")]
        assert [m["role"] for m in stored] == ["user", "assistant"]
        assert stored[0]["content"] == "/release-notes for 2.4"
        [loaded] = stored[1]["tool_calls"]
        assert loaded["name"] == "load_skill" and loaded["arguments"] == {"name": "release-notes"}
        assert stored[1]["content"] == "Here are the notes."


@pytest.mark.django_db
@pytest.mark.parametrize("url", ["/api/agents/any/skills/", "/drf/agents/any/skills/"])
def test_the_skills_endpoint_lists_every_skill_for_the_caller(
    client, django_user_model, monkeypatch, url
):
    from django_ai_sdk.agents.services import AgentService
    from django_ai_sdk.contrib.drf import views as drf_views

    user = django_user_model.objects.create_user(email="u@example.com")
    agent = WithSkills()
    seen_users = []

    async def get(agent_id):
        return agent

    async def has_perms(*args, **kwargs):
        return True

    original = agent.get_skills

    async def get_skills(thread_id="", user=None):
        seen_users.append(user)
        return await original(thread_id, user)

    monkeypatch.setattr(AgentService, "get", get)
    monkeypatch.setattr(AgentService, "has_perms", has_perms)
    monkeypatch.setattr(drf_views, "get_agent", lambda agent_id: agent)
    monkeypatch.setattr(agent, "get_skills", get_skills)
    client.force_login(user)

    body = client.get(url).json()

    assert body == {
        "skills": [
            {"name": "brand-tone", "description": "Use for customer-facing text."},
            {"name": "release-notes", "description": "Use for release notes."},
        ]
    }
    assert seen_users == [user]


@pytest.mark.django_db
@pytest.mark.parametrize("url", ["/api/agents/any/skills/", "/drf/agents/any/skills/"])
def test_without_the_app_the_skills_endpoint_is_not_found(client, django_user_model, url):
    client.force_login(django_user_model.objects.create_user(email="u@example.com"))

    with modify_settings(INSTALLED_APPS={"remove": ["django_ai_sdk.skills"]}):
        assert client.get(url).status_code == 404


def test_without_the_app_no_hook_reads_slash_names():
    from django_ai_sdk.agents.tool_agent import default_hooks

    with modify_settings(INSTALLED_APPS={"remove": ["django_ai_sdk.skills"]}):
        hooks = default_hooks(Plain())

    assert "before_run" not in hooks
