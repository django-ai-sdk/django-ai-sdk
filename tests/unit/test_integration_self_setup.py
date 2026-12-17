from __future__ import annotations

from types import SimpleNamespace

import pytest
from django_ai_sdk.integrations.base import IntegrationStatus
from django_ai_sdk.integrations.github.integration import GitHubIntegration
from django_ai_sdk.integrations.mcp import loader as loader_module
from django_ai_sdk.integrations.mcp.loader import DynamicMCPIntegration
from django_ai_sdk.integrations.mcp.models import MCPOAuthToken
from django_ai_sdk.integrations.mcp.schemas import OAuthMCPIntegrationConfig
from django_ai_sdk.integrations.registry import register, reset_registry
from tests.unit.conftest import send

pytestmark = pytest.mark.django_db(transaction=True)

SERVER_TOOLS = ["list_repos", "create_issue", "search_code"]

URLS = {
    "ninja": ("/api/integrations/", "/api/integrations/{}/{}"),
    "drf": ("/drf/integrations/", "/drf/integrations/{}/{}/"),
}

both_apis = pytest.mark.parametrize("api", ["ninja", "drf"])


@pytest.fixture(autouse=True)
def clean_registry():
    reset_registry()
    yield
    reset_registry()


@pytest.fixture
def tokens_sent(monkeypatch):
    sent = []

    async def fake_connect(url, token, tools, timeout):
        sent.append(token)
        return [SimpleNamespace(name=name) for name in SERVER_TOOLS if not tools or name in tools]

    monkeypatch.setattr(loader_module, "_connect", fake_connect)
    return sent


def install_github(settings, **config):
    settings.AI_SDK_INTEGRATIONS = {"github": config}
    integration = GitHubIntegration()
    register(integration)
    return integration


def connect_with_key(client, api, key):
    return send(client, "post", URLS[api][1].format("github", "connect"), {"key": key})


def put_tools(client, api, tools, name="github"):
    return send(client, "put", URLS[api][1].format(name, "tools"), {"tools": tools})


def get_row(client, api, name="github"):
    response = client.get(URLS[api][0])
    assert response.status_code == 200, response.content
    return {row["name"]: row for row in response.json()}[name]


class TestTokenVendor:
    async def test_a_settings_token_is_shared_and_managed(self, settings, owner, tokens_sent):
        integration = install_github(settings, TOKEN="ghp_shared")

        assert integration.supports_connect is False
        assert integration.can_choose_tools is False
        assert await integration.get_status(owner) == IntegrationStatus.ACTIVE
        assert tokens_sent == ["ghp_shared"]

    async def test_without_a_settings_token_each_user_connects_their_own(self, settings):
        integration = install_github(settings)

        assert not integration.detail
        assert integration.supports_connect is True
        assert integration.connect_kind == "api_key"
        assert integration.can_choose_tools is True

    async def test_a_user_is_disconnected_until_they_set_a_token(
        self, settings, owner, tokens_sent
    ):
        integration = install_github(settings)

        assert await integration.get_status(owner) == IntegrationStatus.DISCONNECTED
        assert await integration.get_tools(owner) == []
        assert tokens_sent == []

    async def test_each_users_own_token_is_used_and_nobody_elses(
        self, settings, owner, stranger, tokens_sent
    ):
        integration = install_github(settings)
        await integration.connect(owner, credential="ghp_owner")

        assert len(await integration.get_tools(owner)) == len(SERVER_TOOLS)
        assert await integration.get_tools(stranger) == []
        assert await integration.get_status(stranger) == IntegrationStatus.DISCONNECTED
        assert tokens_sent == ["ghp_owner"]

    async def test_the_token_is_stored_encrypted_without_a_refresh_token(self, settings, owner):
        integration = install_github(settings)
        await integration.connect(owner, credential="ghp_owner")

        token = await MCPOAuthToken.objects.aget(user=owner, server_name="github")
        assert token.access_token != "ghp_owner"
        assert token.get_access_token() == "ghp_owner"
        assert token.get_refresh_token() == ""
        assert token.expires_at is None

    async def test_disconnect_drops_the_users_token(self, settings, owner, tokens_sent):
        integration = install_github(settings)
        await integration.connect(owner, credential="ghp_owner")

        assert await integration.disconnect(owner) is True
        assert await integration.get_status(owner) == IntegrationStatus.DISCONNECTED


@both_apis
class TestConnectWithKey:
    def test_a_user_connects_with_their_token(self, client, settings, owner, tokens_sent, api):
        install_github(settings)
        client.force_login(owner)

        response = connect_with_key(client, api, "ghp_owner")

        assert response.status_code == 200, response.content
        assert response.json() == {"redirect_url": None, "connected": True}
        row = get_row(client, api)
        assert row["status"] == "active"
        assert row["connected"] is True
        assert row["detail"] is None

    def test_an_empty_key_is_refused(self, client, settings, owner, api):
        install_github(settings)
        client.force_login(owner)

        response = connect_with_key(client, api, "")

        assert response.status_code == 400, response.content
        assert not MCPOAuthToken.objects.exists()

    def test_a_shared_token_takes_no_key(self, client, settings, owner, api):
        install_github(settings, TOKEN="ghp_shared")
        client.force_login(owner)

        assert connect_with_key(client, api, "ghp_owner").status_code == 400
        assert not MCPOAuthToken.objects.exists()


class TestToolFilter:
    async def test_without_a_choice_every_tool_is_active(self, settings, owner, tokens_sent):
        integration = install_github(settings)
        await integration.connect(owner, credential="ghp_owner")

        assert await integration.get_tool_names(owner) == SERVER_TOOLS

    async def test_the_users_choice_filters_the_tools(self, settings, owner, tokens_sent):
        integration = install_github(settings)
        await integration.connect(owner, credential="ghp_owner")

        await integration.set_tools(owner, ["search_code"])

        assert await integration.get_tool_names(owner) == ["search_code"]
        assert await integration.get_available_tool_names(owner) == SERVER_TOOLS

    async def test_one_users_choice_leaves_another_user_alone(
        self, settings, owner, stranger, tokens_sent
    ):
        integration = install_github(settings)
        await integration.connect(owner, credential="ghp_owner")
        await integration.connect(stranger, credential="ghp_stranger")

        await integration.set_tools(owner, ["search_code"])

        assert await integration.get_tool_names(stranger) == SERVER_TOOLS

    async def test_settings_tools_win_over_the_users_choice(self, settings, owner, tokens_sent):
        integration = install_github(settings, TOOLS=["list_repos"])
        await integration.connect(owner, credential="ghp_owner")
        await MCPOAuthToken.objects.filter(user=owner).aupdate(tools=["search_code"])

        assert integration.can_choose_tools is False
        assert [tool.name for tool in await integration.get_tools(owner)] == ["list_repos"]

    async def test_an_empty_choice_means_every_tool(self, settings, owner, tokens_sent):
        integration = install_github(settings)
        await integration.connect(owner, credential="ghp_owner")
        await integration.set_tools(owner, ["search_code"])

        await integration.set_tools(owner, [])

        assert await integration.get_tool_names(owner) == SERVER_TOOLS

    async def test_an_oauth_vendor_takes_the_users_choice_too(self, owner, tokens_sent):
        integration = DynamicMCPIntegration(
            "notion", OAuthMCPIntegrationConfig(url="https://mcp.notion.example")
        )
        token = MCPOAuthToken(user=owner, server_name="notion")
        token.set_tokens({"access_token": "oauth-token"})
        await token.asave()

        await integration.set_tools(owner, ["create_issue"])

        assert await integration.get_tool_names(owner) == ["create_issue"]


@both_apis
class TestSetToolsEndpoint:
    def test_saves_the_callers_choice(self, client, settings, owner, tokens_sent, api):
        install_github(settings)
        client.force_login(owner)
        connect_with_key(client, api, "ghp_owner")

        response = put_tools(client, api, ["search_code", "list_repos", "search_code"])

        assert response.status_code == 200, response.content
        assert response.json() == {"tools": ["search_code", "list_repos"]}
        assert MCPOAuthToken.objects.get(user=owner).tools == ["search_code", "list_repos"]
        assert get_row(client, api)["tool_names"] == ["list_repos", "search_code"]

    def test_refused_when_the_settings_fix_the_tools(
        self, client, settings, owner, tokens_sent, api
    ):
        install_github(settings, TOOLS=["list_repos"])
        client.force_login(owner)
        connect_with_key(client, api, "ghp_owner")

        response = put_tools(client, api, ["search_code"])

        assert response.status_code == 400, response.content
        assert "admin" in response.json()["message"]
        assert MCPOAuthToken.objects.get(user=owner).tools == []

    def test_refused_for_a_shared_token(self, client, settings, owner, tokens_sent, api):
        install_github(settings, TOKEN="ghp_shared")
        client.force_login(owner)

        assert put_tools(client, api, ["search_code"]).status_code == 400

    def test_refused_before_the_caller_connects(self, client, settings, owner, api):
        install_github(settings)
        client.force_login(owner)

        response = put_tools(client, api, ["search_code"])

        assert response.status_code == 400, response.content
        assert "Connect" in response.json()["message"]

    def test_refuses_a_tool_the_server_does_not_offer(
        self, client, settings, owner, tokens_sent, api
    ):
        install_github(settings)
        client.force_login(owner)
        connect_with_key(client, api, "ghp_owner")

        response = put_tools(client, api, ["search_code", "delete_repo"])

        assert response.status_code == 400, response.content
        assert "delete_repo" in response.json()["message"]
        assert MCPOAuthToken.objects.get(user=owner).tools == []

    def test_saves_as_sent_while_the_server_is_unreachable(
        self, client, settings, owner, monkeypatch, api
    ):
        async def unreachable(*args, **kwargs):
            raise ConnectionError("down")

        monkeypatch.setattr(loader_module, "_connect", unreachable)
        install_github(settings)
        client.force_login(owner)
        connect_with_key(client, api, "ghp_owner")

        response = put_tools(client, api, ["search_code"])

        assert response.status_code == 200, response.content
        assert MCPOAuthToken.objects.get(user=owner).tools == ["search_code"]

    def test_an_unknown_integration_is_not_found(self, client, owner, api):
        client.force_login(owner)

        assert put_tools(client, api, [], name="nope").status_code == 404


@both_apis
class TestToolChoiceInTheList:
    def test_open_tools_list_every_offered_tool_once_connected(
        self, client, settings, owner, tokens_sent, api
    ):
        install_github(settings)
        client.force_login(owner)
        connect_with_key(client, api, "ghp_owner")
        put_tools(client, api, ["create_issue"])

        row = get_row(client, api)

        assert row["can_choose_tools"] is True
        assert row["available_tool_names"] == SERVER_TOOLS
        assert row["tool_names"] == ["create_issue"]

    def test_open_tools_list_nothing_before_connecting(self, client, settings, owner, api):
        install_github(settings)
        client.force_login(owner)

        row = get_row(client, api)

        assert row["can_choose_tools"] is True
        assert row["available_tool_names"] == []
        assert row["status"] == "disconnected"

    def test_fixed_tools_list_no_choice(self, client, settings, owner, tokens_sent, api):
        install_github(settings, TOKEN="ghp_shared", TOOLS=["list_repos"])
        client.force_login(owner)

        row = get_row(client, api)

        assert row["can_choose_tools"] is False
        assert row["available_tool_names"] == []
        assert row["tool_names"] == ["list_repos"]
