from __future__ import annotations

import socket

import pytest
from django_ai_sdk.integrations.base import IntegrationStatus
from django_ai_sdk.integrations.mcp.loader import DynamicMCPIntegration
from django_ai_sdk.integrations.mcp.models import MCPOAuthClient, MCPOAuthToken, MCPServerConfig
from django_ai_sdk.integrations.models import IntegrationAccount
from django_ai_sdk.integrations.registry import reset_registry
from tests.unit.conftest import names, send

pytestmark = [pytest.mark.django_db(transaction=True), pytest.mark.usefixtures("public_dns")]

both_apis = pytest.mark.parametrize(
    ("servers_url", "integrations_url"),
    [
        ("/api/integrations/mcp-servers/", "/api/integrations/"),
        ("/drf/integrations/mcp-servers/", "/drf/integrations/"),
    ],
    ids=["ninja", "drf"],
)

SECRET = "s3cret-value"


@pytest.fixture(autouse=True)
def _clean_registry():
    reset_registry()
    yield
    reset_registry()


@pytest.fixture(autouse=True)
def offline_status(monkeypatch):
    async def get_status(self, user=None, agent=None):
        return IntegrationStatus.ACTIVE

    async def get_tool_names(self, user=None):
        return []

    monkeypatch.setattr(DynamicMCPIntegration, "get_status", get_status)
    monkeypatch.setattr(DynamicMCPIntegration, "get_tool_names", get_tool_names)


@pytest.fixture
def private_server(owner):
    server = MCPServerConfig(
        name="private-wiki", url="https://wiki.example.com/mcp", auth="token", owner=owner
    )
    server.set_token(SECRET)
    server.save()
    return server


@pytest.fixture
def shared_server():
    return MCPServerConfig.objects.create(name="shared-docs", url="https://docs.example.com/mcp")


def no_answer(*args, **kwargs):
    raise socket.gaierror("no answer")


@both_apis
class TestVisibility:
    def test_the_owner_sees_their_own_and_the_shared_servers(
        self, client, owner, private_server, shared_server, servers_url, integrations_url
    ):
        client.force_login(owner)

        assert names(client.get(servers_url)) == {"private-wiki", "shared-docs"}
        assert {"private-wiki", "shared-docs"} <= names(client.get(integrations_url))

    def test_another_user_sees_only_the_shared_server(
        self, client, stranger, private_server, shared_server, servers_url, integrations_url
    ):
        client.force_login(stranger)

        assert names(client.get(servers_url)) == {"shared-docs"}
        assert "private-wiki" not in names(client.get(integrations_url))
        assert client.get(f"{servers_url}private-wiki/").status_code == 404

    def test_a_superuser_does_not_see_another_users_private_server(
        self, client, admin, private_server, shared_server, servers_url, integrations_url
    ):
        client.force_login(admin)

        assert names(client.get(servers_url)) == {"shared-docs"}
        assert "private-wiki" not in names(client.get(integrations_url))
        assert client.get(f"{servers_url}private-wiki/").status_code == 404

    def test_an_unknown_name_is_not_found(self, client, owner, servers_url, integrations_url):
        client.force_login(owner)

        assert client.get(f"{servers_url}nope/").status_code == 404


@both_apis
class TestCreate:
    def test_a_user_creates_a_private_server_without_leaking_its_token(
        self, client, owner, servers_url, integrations_url
    ):
        client.force_login(owner)

        response = send(
            client,
            "post",
            servers_url,
            {
                "name": "my-wiki",
                "url": "https://wiki.example.com/mcp",
                "auth": "token",
                "token": SECRET,
            },
        )

        assert response.status_code == 201, response.content
        body = response.json()
        assert SECRET not in response.content.decode()
        assert "token" not in body
        assert "client_secret" not in body
        assert (body["shared"], body["can_manage"], body["has_token"]) == (False, True, True)
        server = MCPServerConfig.objects.get(name="my-wiki")
        assert server.owner_id == owner.pk
        assert server.get_token() == SECRET

    def test_a_user_cannot_create_a_shared_server(
        self, client, owner, servers_url, integrations_url
    ):
        client.force_login(owner)

        response = send(
            client,
            "post",
            servers_url,
            {"name": "team-wiki", "url": "https://wiki.example.com/mcp", "shared": True},
        )

        assert response.status_code == 403, response.content
        assert not MCPServerConfig.objects.filter(name="team-wiki").exists()

    def test_a_superuser_creates_a_shared_server(
        self, client, admin, servers_url, integrations_url
    ):
        client.force_login(admin)

        response = send(
            client,
            "post",
            servers_url,
            {"name": "team-wiki", "url": "https://wiki.example.com/mcp", "shared": True},
        )

        assert response.status_code == 201, response.content
        assert response.json()["shared"] is True
        assert MCPServerConfig.objects.get(name="team-wiki").owner_id is None

    @pytest.mark.parametrize("taken", ["shared-docs", "telegram-support"])
    def test_a_taken_name_is_refused(
        self, client, owner, shared_server, servers_url, integrations_url, taken
    ):
        IntegrationAccount.objects.create(integration_type="telegram", name="telegram-support")
        client.force_login(owner)

        response = send(
            client, "post", servers_url, {"name": taken, "url": "https://wiki.example.com/mcp"}
        )

        assert response.status_code == 400, response.content
        assert not MCPServerConfig.objects.filter(name=taken, owner=owner).exists()

    def test_a_local_url_is_refused(self, client, owner, servers_url, integrations_url):
        client.force_login(owner)

        response = send(
            client, "post", servers_url, {"name": "local", "url": "http://127.0.0.1:8000/mcp"}
        )

        assert response.status_code == 400, response.content
        assert not MCPServerConfig.objects.filter(name="local").exists()

    @pytest.mark.parametrize(
        "payload",
        [
            {"name": "not a slug", "url": "https://wiki.example.com/mcp"},
            {"name": "wiki", "url": "https://wiki.example.com/mcp", "auth": "basic"},
            {"name": "wiki"},
        ],
    )
    def test_a_malformed_body_is_refused(
        self, client, owner, servers_url, integrations_url, payload
    ):
        client.force_login(owner)

        response = send(client, "post", servers_url, payload)

        assert response.status_code == (422 if servers_url.startswith("/api/") else 400)
        assert not MCPServerConfig.objects.exists()


@both_apis
class TestUserServersSetting:
    def post_server(self, client, servers_url):
        return send(
            client,
            "post",
            servers_url,
            {"name": "my-wiki", "url": "https://wiki.example.com/mcp"},
        )

    def test_a_user_may_add_a_server_by_default(
        self, client, owner, servers_url, integrations_url
    ):
        client.force_login(owner)

        assert self.post_server(client, servers_url).status_code == 201

    def test_turned_off_it_refuses_a_users_server(
        self, client, owner, settings, servers_url, integrations_url
    ):
        settings.AI_SDK_USER_MCP_SERVERS = False
        client.force_login(owner)

        response = self.post_server(client, servers_url)

        assert response.status_code == 403, response.content
        assert not MCPServerConfig.objects.filter(name="my-wiki").exists()

    def test_turned_off_a_superuser_still_adds_one(
        self, client, admin, settings, servers_url, integrations_url
    ):
        settings.AI_SDK_USER_MCP_SERVERS = False
        client.force_login(admin)

        assert self.post_server(client, servers_url).status_code == 201


@both_apis
class TestUpdate:
    def test_a_blank_token_keeps_the_stored_one(
        self, client, owner, private_server, servers_url, integrations_url
    ):
        client.force_login(owner)

        response = send(
            client, "patch", f"{servers_url}private-wiki/", {"label": "Wiki", "token": ""}
        )

        assert response.status_code == 200, response.content
        assert response.json()["label"] == "Wiki"
        assert response.json()["has_token"] is True
        assert SECRET not in response.content.decode()
        private_server.refresh_from_db()
        assert private_server.get_token() == SECRET

    def test_a_new_client_secret_replaces_the_stored_one(
        self, client, owner, private_server, servers_url, integrations_url
    ):
        client.force_login(owner)

        response = send(
            client,
            "patch",
            f"{servers_url}private-wiki/",
            {"auth": "oauth", "client_id": "app", "client_secret": "new-secret"},
        )

        assert response.status_code == 200, response.content
        assert "new-secret" not in response.content.decode()
        assert response.json()["has_client_secret"] is True
        private_server.refresh_from_db()
        assert private_server.get_client_secret() == "new-secret"

    def test_the_owner_cannot_share_their_server(
        self, client, owner, private_server, servers_url, integrations_url
    ):
        client.force_login(owner)

        response = send(client, "patch", f"{servers_url}private-wiki/", {"shared": True})

        assert response.status_code == 403, response.content
        private_server.refresh_from_db()
        assert private_server.owner_id == owner.pk

    def test_a_superuser_shares_their_own_server(
        self, client, admin, servers_url, integrations_url
    ):
        server = MCPServerConfig.objects.create(
            name="admin-wiki", url="https://admin.example.com/mcp", owner=admin
        )
        client.force_login(admin)

        response = send(client, "patch", f"{servers_url}admin-wiki/", {"shared": True})

        assert response.status_code == 200, response.content
        assert response.json()["shared"] is True
        server.refresh_from_db()
        assert server.owner_id is None

    def test_a_superuser_cannot_share_another_users_server(
        self, client, admin, private_server, servers_url, integrations_url
    ):
        client.force_login(admin)

        response = send(client, "patch", f"{servers_url}private-wiki/", {"shared": True})

        assert response.status_code == 404, response.content
        private_server.refresh_from_db()
        assert private_server.owner_id is not None

    def test_a_user_cannot_change_a_shared_server(
        self, client, owner, shared_server, servers_url, integrations_url
    ):
        client.force_login(owner)

        response = send(client, "patch", f"{servers_url}shared-docs/", {"label": "Mine"})

        assert response.status_code == 403, response.content
        assert client.get(f"{servers_url}shared-docs/").json()["can_manage"] is False

    def test_a_server_whose_host_stopped_resolving_can_still_be_changed(
        self, client, owner, private_server, monkeypatch, servers_url, integrations_url
    ):
        client.force_login(owner)
        monkeypatch.setattr(socket, "getaddrinfo", no_answer)

        response = send(
            client, "patch", f"{servers_url}private-wiki/", {"label": "Gone", "enabled": False}
        )

        assert response.status_code == 200, response.content
        private_server.refresh_from_db()
        assert (private_server.label, private_server.enabled) == ("Gone", False)

    def test_a_url_that_does_not_resolve_is_refused(
        self, client, owner, private_server, monkeypatch, servers_url, integrations_url
    ):
        client.force_login(owner)
        monkeypatch.setattr(socket, "getaddrinfo", no_answer)

        response = send(
            client, "patch", f"{servers_url}private-wiki/", {"url": "https://gone.example/mcp"}
        )

        assert response.status_code == 400, response.content
        private_server.refresh_from_db()
        assert private_server.url == "https://wiki.example.com/mcp"

    def test_a_local_url_is_refused(
        self, client, owner, private_server, servers_url, integrations_url
    ):
        client.force_login(owner)

        response = send(
            client, "patch", f"{servers_url}private-wiki/", {"url": "http://localhost/mcp"}
        )

        assert response.status_code == 400, response.content
        private_server.refresh_from_db()
        assert private_server.url == "https://wiki.example.com/mcp"


@both_apis
class TestDelete:
    def test_the_owner_deletes_their_server(
        self, client, owner, private_server, servers_url, integrations_url
    ):
        client.force_login(owner)

        response = client.delete(f"{servers_url}private-wiki/")

        assert response.status_code == 204, response.content
        assert not MCPServerConfig.objects.filter(name="private-wiki").exists()

    def test_another_user_cannot_delete_a_server(
        self, client, stranger, private_server, shared_server, servers_url, integrations_url
    ):
        client.force_login(stranger)

        assert client.delete(f"{servers_url}private-wiki/").status_code == 404
        assert client.delete(f"{servers_url}shared-docs/").status_code == 403
        assert MCPServerConfig.objects.count() == 2

    def test_a_superuser_deletes_a_shared_server_but_not_a_private_one(
        self, client, admin, private_server, shared_server, servers_url, integrations_url
    ):
        client.force_login(admin)

        assert client.delete(f"{servers_url}private-wiki/").status_code == 404
        assert client.delete(f"{servers_url}shared-docs/").status_code == 204
        assert list(MCPServerConfig.objects.values_list("name", flat=True)) == ["private-wiki"]


def test_deleting_the_owner_deletes_their_servers(owner, private_server, shared_server):
    owner.delete()

    assert list(MCPServerConfig.objects.values_list("name", flat=True)) == ["shared-docs"]


def test_deleting_a_server_deletes_its_stored_tokens(owner, private_server, shared_server):
    MCPOAuthToken.objects.create(user=owner, server_name="private-wiki", access_token="a")
    MCPOAuthToken.objects.create(user=owner, server_name="shared-docs", access_token="b")
    MCPOAuthClient.objects.create(
        server_name="private-wiki", client_id="c", redirect_uri="https://studio.example.com/cb"
    )

    private_server.delete()

    assert list(MCPOAuthToken.objects.values_list("server_name", flat=True)) == ["shared-docs"]
    assert not MCPOAuthClient.objects.exists()
