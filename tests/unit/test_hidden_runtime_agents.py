from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest


@pytest.mark.django_db
@pytest.mark.asyncio
class TestHiddenRuntimeAgents:
    async def list_names(self) -> list[str]:
        from django_ai_sdk.agents.services import AgentService, registry

        with (
            patch.object(registry, "visible", return_value={}),
            patch.object(AgentService, "has_perms", AsyncMock()),
        ):
            agents = await AgentService.list_agents(user=None)
        return sorted(agent["name"] for agent in agents)

    async def test_hidden_agent_is_left_out_of_the_list(self) -> None:
        from django_ai_sdk.agents.models import AgentSettings

        await AgentSettings.objects.acreate(name="Lead", slug="lead", model="m")
        await AgentSettings.objects.acreate(name="Helper", slug="helper", model="m", hidden=True)

        names = await self.list_names()
        assert "Lead" in names
        assert "Helper" not in names

    async def test_runtime_agent_carries_the_flag(self) -> None:
        from django_ai_sdk.agents.config import get_runtime_agent_class
        from django_ai_sdk.agents.models import AgentSettings

        config = await AgentSettings.objects.acreate(
            name="Helper", slug="helper-flag", model="m", hidden=True
        )

        assert get_runtime_agent_class(None)(config).hidden is True

    async def test_create_and_update_set_the_flag(self) -> None:
        from django_ai_sdk.agents.services import AgentService

        with patch.object(AgentService, "has_perms", AsyncMock()):
            config = await AgentService.create_runtime_agent(
                {"name": "Helper", "slug": "helper-crud", "model": "gpt-4o", "hidden": True},
                user=None,
            )
            assert config.hidden is True
            config = await AgentService.update_runtime_agent(
                str(config.id), {"hidden": False}, user=None
            )
        assert config.hidden is False
