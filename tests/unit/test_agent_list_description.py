from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest

from django_ai_sdk.agents import Agent
from django_ai_sdk.permissions import AllowAll


class Described(Agent):
    _skip_auto_register = True
    permissions = [AllowAll]
    name = "described"
    model = "fake"
    description = "Answers billing questions.\nAnd more detail nobody needs in a picker."


class Plain(Agent):
    _skip_auto_register = True
    permissions = [AllowAll]
    name = "plain"
    model = "fake"


@pytest.mark.django_db
@pytest.mark.asyncio
async def test_each_listed_agent_carries_a_one_line_description():
    from django_ai_sdk.agents.models import AgentSettings
    from django_ai_sdk.agents.services import AgentService, registry

    await AgentSettings.objects.acreate(name="Runtime", slug="runtime", model="m")
    with (
        patch.object(registry, "visible", return_value={"d": Described(), "p": Plain()}),
        patch.object(AgentService, "has_perms", AsyncMock()),
    ):
        agents = await AgentService.list_agents(user=None)

    described = {agent["name"]: agent["description"] for agent in agents}
    assert described == {
        "described": "Answers billing questions.",
        "plain": "",
        "Runtime": "",
    }
