from __future__ import annotations

import socket

import pytest
from django_ai_sdk.integrations.api.base import APIIntegration
from django_ai_sdk.integrations.mcp.loader import DynamicMCPIntegration
from django_ai_sdk.integrations.mcp.models import MCPServerConfig
from django_ai_sdk.integrations.mcp.schemas import StaticMCPIntegrationConfig
from django_ai_sdk.integrations.registry import (
    get_all_integrations,
    get_integrations,
    invalidate_db_rows_cache,
    register,
    reset_registry,
)

from django.db import connection
from django.test.utils import CaptureQueriesContext

pytestmark = pytest.mark.django_db(transaction=True)


@pytest.fixture(autouse=True)
def _clean_registry():
    reset_registry()
    yield
    reset_registry()


class TestToIntegration:
    async def test_builds_a_dynamic_mcp_integration(self):
        row = await MCPServerConfig.objects.acreate(
            name="zendesk-1",
            label="Zendesk",
            hint="Support tickets and macros",
            url="https://zendesk.example.com/mcp",
            auth="static",
        )

        integration = row.to_integration()

        assert isinstance(integration, DynamicMCPIntegration)
        assert integration.name == "zendesk-1"
        assert integration.label == "Zendesk"
        assert integration.hint == "Support tickets and macros"

    async def test_reports_needs_setup_instead_of_raising_on_a_bad_row(self):
        row = await MCPServerConfig.objects.acreate(
            name="broken-1", url="https://x", auth="token", token=""
        )

        integration = row.to_integration()

        assert integration.detail is not None

    def test_detail_can_be_set_like_on_any_integration(self):
        integration = DynamicMCPIntegration(
            "zendesk-x", StaticMCPIntegrationConfig(url="https://x", label="Zendesk")
        )

        integration.detail = "token revoked"

        assert integration.detail == "token revoked"


class TestRegistryMerge:
    async def test_enabled_db_row_is_returned(self):
        await MCPServerConfig.objects.acreate(
            name="zendesk-2", url="https://x", auth="static"
        )

        integrations = await get_all_integrations()

        assert "zendesk-2" in integrations
        assert isinstance(integrations["zendesk-2"], DynamicMCPIntegration)

    async def test_disabled_db_row_is_not_returned(self):
        await MCPServerConfig.objects.acreate(
            name="zendesk-3", url="https://x", auth="static", enabled=False
        )

        assert "zendesk-3" not in await get_all_integrations()

    async def test_get_integrations_resolves_db_declared_names_too(self):
        await MCPServerConfig.objects.acreate(
            name="zendesk-4", url="https://x", auth="static"
        )

        assert list(await get_integrations(["zendesk-4", "nope"])) == ["zendesk-4"]

    async def test_installed_app_wins_over_a_same_named_db_row(self):
        class CodeZendesk(APIIntegration):
            name = "zendesk-5"
            tools = []

        code_instance = CodeZendesk()
        register(code_instance)
        await MCPServerConfig.objects.acreate(
            name="zendesk-5", url="https://x", auth="static"
        )

        integrations = await get_all_integrations()

        assert integrations["zendesk-5"] is code_instance

    async def test_warns_once_when_an_enabled_row_is_shadowed(self, caplog):
        class CodeShadow(APIIntegration):
            name = "zendesk-5b"
            tools = []

        register(CodeShadow())
        await MCPServerConfig.objects.acreate(
            name="zendesk-5b", url="https://x", auth="static", enabled=True
        )

        with caplog.at_level("WARNING"):
            await get_all_integrations()
            await get_all_integrations()

        shadow_warnings = [r for r in caplog.records if "zendesk-5b" in r.message]
        assert len(shadow_warnings) == 1
        assert "already registers an integration" in shadow_warnings[0].message

    async def test_does_not_warn_when_the_shadowed_row_is_disabled(self, caplog):
        class CodeShadowOff(APIIntegration):
            name = "zendesk-5c"
            tools = []

        register(CodeShadowOff())
        await MCPServerConfig.objects.acreate(
            name="zendesk-5c", url="https://x", auth="static", enabled=False
        )

        with caplog.at_level("WARNING"):
            await get_all_integrations()

        assert not [r for r in caplog.records if "zendesk-5c" in r.message]

    async def test_built_integration_is_cached_across_calls(self):
        await MCPServerConfig.objects.acreate(
            name="zendesk-6", url="https://x", auth="static"
        )

        first = (await get_all_integrations())["zendesk-6"]
        second = (await get_all_integrations())["zendesk-6"]

        assert first is second

    async def test_cache_is_invalidated_when_the_row_changes(self):
        row = await MCPServerConfig.objects.acreate(
            name="zendesk-7", url="https://x", auth="static"
        )

        first = (await get_all_integrations())["zendesk-7"]
        row.label = "Renamed"
        await row.asave()
        second = (await get_all_integrations())["zendesk-7"]

        assert first is not second
        assert second.label == "Renamed"


class TestRowsListCache:
    async def test_second_call_reuses_the_cached_rows_list(self):
        row = await MCPServerConfig.objects.acreate(
            name="zendesk-8", url="https://x", auth="static"
        )
        await get_all_integrations()

        # .aupdate() is a queryset UPDATE, not save() -- it sends no post_save signal.
        await MCPServerConfig.objects.filter(pk=row.pk).aupdate(enabled=False)

        assert "zendesk-8" in await get_all_integrations()

        invalidate_db_rows_cache()

        assert "zendesk-8" not in await get_all_integrations()

    async def test_saving_a_row_invalidates_the_cache_immediately(self):
        row = await MCPServerConfig.objects.acreate(
            name="zendesk-9", url="https://x", auth="static", enabled=False
        )
        assert "zendesk-9" not in await get_all_integrations()

        row.enabled = True
        await row.asave()

        assert "zendesk-9" in await get_all_integrations()

    async def test_deleting_a_row_invalidates_the_cache_immediately(self):
        row = await MCPServerConfig.objects.acreate(
            name="zendesk-10", url="https://x", auth="static"
        )
        assert "zendesk-10" in await get_all_integrations()

        await row.adelete()

        assert "zendesk-10" not in await get_all_integrations()


class TestUrlValidation:
    async def test_rejects_a_loopback_url(self):
        with pytest.raises(ValueError):
            await MCPServerConfig.objects.acreate(
                name="ssrf-1", url="http://127.0.0.1:8000/mcp", auth="static"
            )

    async def test_rejects_localhost(self):
        with pytest.raises(ValueError):
            await MCPServerConfig.objects.acreate(
                name="ssrf-2", url="http://localhost/mcp", auth="static"
            )

    async def test_rejects_a_private_ip(self):
        with pytest.raises(ValueError):
            await MCPServerConfig.objects.acreate(
                name="ssrf-3", url="http://10.0.0.5/mcp", auth="static"
            )

    async def test_rejects_the_cloud_metadata_ip(self):
        with pytest.raises(ValueError):
            await MCPServerConfig.objects.acreate(
                name="ssrf-4",
                url="http://169.254.169.254/latest/meta-data/",
                auth="static",
            )

    async def test_rejects_a_hostname_that_resolves_to_a_private_ip(self, monkeypatch):
        monkeypatch.setattr(
            socket,
            "getaddrinfo",
            lambda *a, **k: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.0.0.5", 0))],
        )
        with pytest.raises(ValueError):
            await MCPServerConfig.objects.acreate(
                name="ssrf-6", url="https://rebind.example.com/mcp", auth="static"
            )

    async def test_allows_a_public_hostname(self):
        row = await MCPServerConfig.objects.acreate(
            name="ssrf-5", url="https://zendesk.example.com/mcp", auth="static"
        )
        assert row.pk is not None


class TestOwnedServer:
    async def test_only_its_owner_uses_an_owned_server(self):
        from django_ai_sdk.integrations.registry import get_owned_integrations
        from django_ai_sdk.integrations.services import IntegrationService
        from tests.factories.db import UserFactory

        owner = await UserFactory.acreate()
        other = await UserFactory.acreate()
        await MCPServerConfig.objects.acreate(
            name="mine", url="https://mine.example.com/mcp", auth="static", owner=owner
        )
        await MCPServerConfig.objects.acreate(
            name="team", url="https://team.example.com/mcp", auth="static"
        )

        integration = (await get_integrations(["mine"]))["mine"]
        assert await integration.has_perms(owner)
        assert not await integration.has_perms(other)
        assert list(await get_owned_integrations(owner)) == ["mine"]
        assert await get_owned_integrations(other) == {}

        listed = {row.name: row.owned for row in await IntegrationService.list_for_user(other)}
        assert "mine" not in listed
        assert listed.get("team") is False
        admin = await UserFactory.acreate(is_superuser=True)
        assert "mine" not in {row.name for row in await IntegrationService.list_for_user(admin)}

    async def test_an_agent_gives_the_owner_their_own_servers(self):
        from django_ai_sdk.agents.base import Agent
        from tests.factories.db import UserFactory

        owner = await UserFactory.acreate()
        other = await UserFactory.acreate()
        await MCPServerConfig.objects.acreate(
            name="mine-too", url="https://mine.example.com/mcp", auth="static", owner=owner
        )

        class PersonalAgent(Agent):
            _skip_auto_register = True
            owned_integrations = True

        agent = PersonalAgent()
        assert [i.name for i in await agent._allowed_integrations(owner)] == ["mine-too"]
        assert await agent._allowed_integrations(other) == []
        agent.owned_integrations = False
        assert await agent._allowed_integrations(owner) == []

    async def test_an_assistant_takes_only_shared_and_its_editors_own_servers(self):
        from django_ai_sdk.agents.models import AgentUser
        from django_ai_sdk.agents.services import AgentService
        from django_ai_sdk.errors import UserError
        from tests.factories.db import UserFactory

        owner = await UserFactory.acreate()
        other = await UserFactory.acreate()
        await MCPServerConfig.objects.acreate(
            name="mine", url="https://mine.example.com/mcp", auth="static", owner=owner
        )
        await MCPServerConfig.objects.acreate(
            name="team", url="https://team.example.com/mcp", auth="static"
        )

        with pytest.raises(UserError, match="Integrations of another user: mine"):
            await AgentService.create_runtime_agent(
                {"name": "Helper", "integrations": ["team", "mine"]}, user=other
            )
        with pytest.raises(UserError, match="Unknown integrations: gone"):
            await AgentService.create_runtime_agent(
                {"name": "Helper", "integrations": ["gone"]}, user=owner
            )
        config = await AgentService.create_runtime_agent(
            {"name": "Helper", "integrations": ["team", "mine"]}, user=owner
        )
        await AgentUser.objects.acreate(agent=config, user=other, can_manage=True)

        # A co-editor keeps what is there, but adds nothing of someone else's.
        await AgentService.update_runtime_agent(
            str(config.id), {"integrations": ["mine", "team"]}, user=other
        )
        await AgentService.update_runtime_agent(
            str(config.id), {"integrations": ["team"]}, user=other
        )
        with pytest.raises(UserError, match="Integrations of another user: mine"):
            await AgentService.update_runtime_agent(
                str(config.id), {"integrations": ["team", "mine"]}, user=other
            )
