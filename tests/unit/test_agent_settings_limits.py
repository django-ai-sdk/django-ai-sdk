from __future__ import annotations

import json
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from django_ai_sdk.agents.config import get_runtime_agent_class
from django_ai_sdk.agents.models import AgentSettings, AgentUser
from django_ai_sdk.agents.services import AgentService
from django_ai_sdk.agents.tool_agent import default_hooks
from django_ai_sdk.errors import UserError
from django_ai_sdk.testing import FakeLLM
from haystack.hooks.backup_answer import BackupAnswerHook
from haystack.hooks.budget import StepBudgetReminderHook, TokenBudgetHook
from haystack.hooks.compaction import CompactionHook

pytestmark = pytest.mark.filterwarnings("ignore::haystack.utils.experimental.ExperimentalWarning")

LIMIT_HOOKS = {CompactionHook, TokenBudgetHook, StepBudgetReminderHook, BackupAnswerHook}
LIMITS = {
    "compaction": True,
    "max_total_tokens": 50_000,
    "remind_within_steps": 2,
    "backup_answer": True,
}
MAX_AGENT_STEPS = get_runtime_agent_class().max_agent_steps


def hook_types(agent: Any) -> set[type]:
    with patch.object(type(agent), "llm", staticmethod(FakeLLM("ok"))):
        hooks = default_hooks(agent)
    return {type(hook) for items in hooks.values() for hook in items}


@pytest.fixture
def user(django_user_model):
    return django_user_model.objects.create(email="owner@example.com")


@pytest.fixture
def config(user) -> AgentSettings:
    config = AgentSettings.objects.create(name="Researcher", slug="researcher", model="gpt-4o")
    AgentUser.objects.create(agent=config, user=user, can_manage=True)
    return config


@pytest.mark.django_db
class TestRuntimeAgentLimits:
    def test_saved_limits_reach_the_runtime_agent_and_its_hooks(self, config):
        AgentSettings.objects.filter(pk=config.pk).update(**LIMITS)
        config.refresh_from_db()

        agent = get_runtime_agent_class(config.agent)(config)

        assert {name: getattr(agent, name) for name in LIMITS} == LIMITS
        assert LIMIT_HOOKS <= hook_types(agent)

    def test_without_limits_the_sdk_defaults_hold(self, config):
        agent = get_runtime_agent_class(config.agent)(config)

        assert (agent.compaction, agent.max_total_tokens) == (None, None)
        assert (agent.remind_within_steps, agent.backup_answer) == (None, False)
        assert not LIMIT_HOOKS & hook_types(agent)


@pytest.mark.django_db(transaction=True)
@pytest.mark.asyncio
class TestServiceLimits:
    async def test_create_and_update_store_the_limits(self):
        with patch.object(AgentService, "has_perms", AsyncMock()):
            config = await AgentService.create_runtime_agent(
                {"name": "Researcher", "slug": "researcher-crud", **LIMITS}, user=None
            )
            assert {name: getattr(config, name) for name in LIMITS} == LIMITS
            config = await AgentService.update_runtime_agent(
                str(config.id), {"compaction": None, "backup_answer": False}, user=None
            )
        await config.arefresh_from_db()
        assert (config.compaction, config.backup_answer) == (None, False)
        assert config.remind_within_steps == 2

    async def test_a_reminder_beyond_the_agent_steps_is_refused(self):
        with (
            patch.object(AgentService, "has_perms", AsyncMock()),
            pytest.raises(UserError, match=f"Warn at most {MAX_AGENT_STEPS} steps"),
        ):
            await AgentService.create_runtime_agent(
                {"name": "Researcher", "remind_within_steps": MAX_AGENT_STEPS + 1}, user=None
            )
        assert not await AgentSettings.objects.aexists()

    async def test_an_update_beyond_the_agent_steps_is_refused(self):
        config = await AgentSettings.objects.acreate(name="Researcher", slug="r", model="m")
        with (
            patch.object(AgentService, "has_perms", AsyncMock()),
            pytest.raises(UserError, match="Warn at most"),
        ):
            await AgentService.update_runtime_agent(
                str(config.id), {"remind_within_steps": MAX_AGENT_STEPS + 1}, user=None
            )
        await config.arefresh_from_db()
        assert config.remind_within_steps is None


@pytest.mark.django_db(transaction=True)
@pytest.mark.parametrize(
    ("prefix", "invalid"),
    [("/api/agents/runtimes/", 422), ("/drf/runtime-agents/", 400)],
    ids=["ninja", "drf"],
)
class TestLimitsApi:
    def test_the_limits_round_trip(self, client, user, prefix, invalid):
        client.force_login(user)

        created = client.post(
            prefix, json.dumps({"name": "Researcher", **LIMITS}), content_type="application/json"
        )
        assert created.status_code in (200, 201), created.content
        assert {name: created.json()[name] for name in LIMITS} == LIMITS

        updated = client.patch(
            f"{prefix}{created.json()['id']}/",
            json.dumps({"max_total_tokens": 80_000, "compaction": None}),
            content_type="application/json",
        )
        assert updated.status_code == 200, updated.content
        assert (updated.json()["max_total_tokens"], updated.json()["compaction"]) == (80_000, None)
        config = AgentSettings.objects.get(id=created.json()["id"])
        assert (config.max_total_tokens, config.compaction) == (80_000, None)

    def test_the_defaults_a_form_needs_are_returned(
        self, client, user, config, prefix, invalid, settings
    ):
        settings.AI_SDK_COMPACTION = True
        client.force_login(user)

        response = client.get(f"{prefix}{config.id}/")

        assert response.status_code == 200, response.content
        assert (response.json()["compaction_default"], response.json()["max_agent_steps"]) == (
            True,
            MAX_AGENT_STEPS,
        )

    @pytest.mark.parametrize(
        "payload",
        [{"max_total_tokens": 0}, {"remind_within_steps": 0}, {"remind_within_steps": -1}],
    )
    def test_limits_below_one_are_refused(self, client, user, config, prefix, invalid, payload):
        client.force_login(user)

        response = client.patch(
            f"{prefix}{config.id}/", json.dumps(payload), content_type="application/json"
        )

        assert response.status_code == invalid, response.content
        config.refresh_from_db()
        assert (config.max_total_tokens, config.remind_within_steps) == (None, None)

    def test_a_reminder_beyond_the_agent_steps_is_refused(
        self, client, user, config, prefix, invalid
    ):
        client.force_login(user)

        response = client.patch(
            f"{prefix}{config.id}/",
            json.dumps({"remind_within_steps": MAX_AGENT_STEPS + 1}),
            content_type="application/json",
        )

        assert response.status_code == 400, response.content
        config.refresh_from_db()
        assert config.remind_within_steps is None
