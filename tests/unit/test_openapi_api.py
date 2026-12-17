from __future__ import annotations

import json
import socket

import pytest
from django_ai_sdk.integrations.base import IntegrationStatus
from django_ai_sdk.integrations.mcp.models import MCPServerConfig
from django_ai_sdk.integrations.openapi.loader import OpenAPIIntegration
from django_ai_sdk.integrations.openapi.models import OpenAPIIntegrationConfig
from django_ai_sdk.integrations.openapi.spec import MAX_SPEC_LENGTH
from django_ai_sdk.integrations.registry import reset_registry
from tests.unit.conftest import names, send

pytestmark = [pytest.mark.django_db(transaction=True), pytest.mark.usefixtures("public_dns")]

both_apis = pytest.mark.parametrize(
    ("apis_url", "integrations_url"),
    [
        ("/api/integrations/apis/", "/api/integrations/"),
        ("/drf/integrations/apis/", "/drf/integrations/"),
    ],
    ids=["ninja", "drf"],
)

SECRET = "s3cret-value"

SPEC = json.dumps(
    {
        "openapi": "3.0.3",
        "info": {"title": "Wiki", "version": "1"},
        "servers": [{"url": "https://api.wiki.example"}],
        "paths": {
            "/pages/{pageId}": {
                "get": {
                    "operationId": "getPage",
                    "summary": "Read a page.",
                    "parameters": [
                        {"name": "pageId", "in": "path", "required": True, "schema": {}}
                    ],
                }
            },
            "/pages": {"post": {"operationId": "createPage", "summary": "Create a page."}},
        },
    }
)


@pytest.fixture(autouse=True)
def _clean_registry():
    reset_registry()
    yield
    reset_registry()


@pytest.fixture(autouse=True)
def offline_status(monkeypatch):
    async def get_status(self, user=None, agent=None):
        return IntegrationStatus.ACTIVE

    monkeypatch.setattr(OpenAPIIntegration, "get_status", get_status)


@pytest.fixture
def private_api(owner):
    api = OpenAPIIntegrationConfig(name="private-wiki", spec=SPEC, owner=owner)
    api.set_key(SECRET)
    api.save()
    return api


@pytest.fixture
def shared_api():
    return OpenAPIIntegrationConfig.objects.create(name="shared-wiki", spec=SPEC)


def no_answer(*args, **kwargs):
    raise socket.gaierror("no answer")


@both_apis
class TestVisibility:
    def test_the_owner_sees_their_own_and_the_shared_apis(
        self, client, owner, private_api, shared_api, apis_url, integrations_url
    ):
        client.force_login(owner)

        assert names(client.get(apis_url)) == {"private-wiki", "shared-wiki"}
        assert {"private-wiki", "shared-wiki"} <= names(client.get(integrations_url))

    def test_another_user_sees_only_the_shared_api(
        self, client, stranger, private_api, shared_api, apis_url, integrations_url
    ):
        client.force_login(stranger)

        assert names(client.get(apis_url)) == {"shared-wiki"}
        assert "private-wiki" not in names(client.get(integrations_url))
        assert client.get(f"{apis_url}private-wiki/").status_code == 404

    def test_a_superuser_sees_only_shared_and_their_own(
        self, client, admin, private_api, shared_api, apis_url, integrations_url
    ):
        client.force_login(admin)

        assert names(client.get(apis_url)) == {"shared-wiki"}

    def test_an_api_lists_the_operations_of_its_spec(
        self, client, owner, private_api, apis_url, integrations_url
    ):
        client.force_login(owner)

        body = client.get(f"{apis_url}private-wiki/").json()

        assert [operation["id"] for operation in body["spec_operations"]] == ["getPage", "createPage"]
        assert (body["shared"], body["can_manage"], body["has_key"]) == (False, True, True)
        assert SECRET not in json.dumps(body)


@both_apis
class TestUserServersSetting:
    def test_turned_off_it_refuses_a_users_api(
        self, client, owner, settings, apis_url, integrations_url
    ):
        settings.AI_SDK_USER_MCP_SERVERS = False
        client.force_login(owner)

        response = send(client, "post", apis_url, {"name": "my-wiki", "spec": SPEC})

        assert response.status_code == 403, response.content
        assert not OpenAPIIntegrationConfig.objects.filter(name="my-wiki").exists()

    def test_turned_off_a_superuser_still_adds_one(
        self, client, admin, settings, apis_url, integrations_url
    ):
        settings.AI_SDK_USER_MCP_SERVERS = False
        client.force_login(admin)

        response = send(client, "post", apis_url, {"name": "my-wiki", "spec": SPEC})

        assert response.status_code == 201, response.content


@both_apis
class TestCreate:
    def test_a_user_creates_a_private_api_without_leaking_its_key(
        self, client, owner, apis_url, integrations_url
    ):
        client.force_login(owner)

        response = send(
            client,
            "post",
            apis_url,
            {"name": "my-wiki", "spec": SPEC, "operations": ["getPage"], "key": SECRET},
        )

        assert response.status_code == 201, response.content
        assert SECRET not in response.content.decode()
        assert "key" not in response.json()
        api = OpenAPIIntegrationConfig.objects.get(name="my-wiki")
        assert api.owner_id == owner.pk
        assert api.operations == ["getPage"]
        assert api.get_key() == SECRET

    def test_a_user_cannot_create_a_shared_api(self, client, owner, apis_url, integrations_url):
        client.force_login(owner)

        response = send(client, "post", apis_url, {"name": "team", "spec": SPEC, "shared": True})

        assert response.status_code == 403, response.content
        assert not OpenAPIIntegrationConfig.objects.filter(name="team").exists()

    def test_a_superuser_creates_a_shared_api(self, client, admin, apis_url, integrations_url):
        client.force_login(admin)

        response = send(client, "post", apis_url, {"name": "team", "spec": SPEC, "shared": True})

        assert response.status_code == 201, response.content
        assert OpenAPIIntegrationConfig.objects.get(name="team").owner_id is None

    def test_a_name_an_mcp_server_uses_is_refused(self, client, owner, apis_url, integrations_url):
        MCPServerConfig.objects.create(name="wiki", url="https://wiki.example.com/mcp")
        client.force_login(owner)

        response = send(client, "post", apis_url, {"name": "wiki", "spec": SPEC})

        assert response.status_code == 400, response.content
        assert not OpenAPIIntegrationConfig.objects.exists()

    def test_a_name_taken_while_it_was_checked_is_refused(
        self, client, owner, monkeypatch, apis_url, integrations_url
    ):
        OpenAPIIntegrationConfig.objects.create(name="wiki", spec=SPEC)
        monkeypatch.setattr(
            "django_ai_sdk.integrations.rows.is_integration_name_taken", lambda name: False
        )
        client.force_login(owner)

        response = send(client, "post", apis_url, {"name": "wiki", "spec": SPEC})

        assert response.status_code == 400, response.content
        assert OpenAPIIntegrationConfig.objects.count() == 1

    def test_a_spec_without_operations_is_refused(self, client, owner, apis_url, integrations_url):
        client.force_login(owner)

        response = send(client, "post", apis_url, {"name": "wiki", "spec": "openapi: 3.0.0"})

        assert response.status_code == 400, response.content
        assert not OpenAPIIntegrationConfig.objects.exists()

    def test_an_anonymous_user_cannot_create_one(self, client, apis_url, integrations_url):
        response = send(client, "post", apis_url, {"name": "wiki", "spec": SPEC})

        assert response.status_code in (401, 403), response.content


@both_apis
class TestSpecSize:
    @pytest.fixture(autouse=True)
    def allow_large_bodies(self, settings):
        settings.DATA_UPLOAD_MAX_MEMORY_SIZE = None

    def test_a_spec_over_the_limit_is_refused(
        self, client, owner, private_api, apis_url, integrations_url
    ):
        client.force_login(owner)
        spec = SPEC + " " * MAX_SPEC_LENGTH

        created = send(client, "post", apis_url, {"name": "wiki", "spec": spec})
        changed = send(client, "patch", f"{apis_url}private-wiki/", {"spec": spec})
        previewed = send(client, "post", f"{apis_url}preview/", {"spec": spec})

        expected = 422 if apis_url.startswith("/api/") else 400
        assert [created.status_code, changed.status_code, previewed.status_code] == [expected] * 3
        assert list(OpenAPIIntegrationConfig.objects.values_list("name", "spec")) == [
            ("private-wiki", SPEC)
        ]

    def test_a_spec_at_the_limit_is_read(self, client, owner, apis_url, integrations_url):
        client.force_login(owner)
        spec = SPEC + " " * (MAX_SPEC_LENGTH - len(SPEC))

        response = send(client, "post", f"{apis_url}preview/", {"spec": spec})

        assert response.status_code == 200, response.content[:500]


@both_apis
class TestChange:
    def test_the_owner_changes_their_api_and_a_blank_key_keeps_the_stored_one(
        self, client, owner, private_api, apis_url, integrations_url
    ):
        client.force_login(owner)

        response = send(client, "patch", f"{apis_url}private-wiki/", {"label": "Wiki", "key": ""})

        assert response.status_code == 200, response.content
        private_api.refresh_from_db()
        assert private_api.label == "Wiki"
        assert private_api.get_key() == SECRET

    def test_an_api_whose_host_stopped_resolving_can_still_be_changed(
        self, client, owner, private_api, monkeypatch, apis_url, integrations_url
    ):
        client.force_login(owner)
        monkeypatch.setattr(socket, "getaddrinfo", no_answer)

        response = send(
            client, "patch", f"{apis_url}private-wiki/", {"label": "Gone", "enabled": False}
        )

        assert response.status_code == 200, response.content
        private_api.refresh_from_db()
        assert (private_api.label, private_api.enabled) == ("Gone", False)

    def test_a_base_url_that_does_not_resolve_is_refused(
        self, client, owner, private_api, monkeypatch, apis_url, integrations_url
    ):
        client.force_login(owner)
        monkeypatch.setattr(socket, "getaddrinfo", no_answer)

        response = send(
            client, "patch", f"{apis_url}private-wiki/", {"base_url": "https://gone.example"}
        )

        assert response.status_code == 400, response.content
        private_api.refresh_from_db()
        assert private_api.base_url == ""

    def test_another_user_cannot_change_or_delete_it(
        self, client, stranger, private_api, shared_api, apis_url, integrations_url
    ):
        client.force_login(stranger)

        assert send(client, "patch", f"{apis_url}private-wiki/", {}).status_code == 404
        assert send(client, "patch", f"{apis_url}shared-wiki/", {}).status_code == 403
        assert client.delete(f"{apis_url}shared-wiki/").status_code == 403
        assert OpenAPIIntegrationConfig.objects.count() == 2

    def test_only_a_superuser_may_share_an_api(
        self, client, owner, private_api, apis_url, integrations_url
    ):
        client.force_login(owner)

        response = send(client, "patch", f"{apis_url}private-wiki/", {"shared": True})

        assert response.status_code == 403, response.content
        private_api.refresh_from_db()
        assert private_api.owner_id == owner.pk

    def test_a_change_without_shared_keeps_a_shared_api_shared(
        self, client, admin, shared_api, apis_url, integrations_url
    ):
        client.force_login(admin)

        response = send(client, "patch", f"{apis_url}shared-wiki/", {"label": "Docs"})

        assert response.status_code == 200, response.content
        assert response.json()["shared"] is True
        shared_api.refresh_from_db()
        assert (shared_api.label, shared_api.owner_id) == ("Docs", None)

    def test_a_superuser_deletes_a_shared_api(
        self, client, admin, shared_api, apis_url, integrations_url
    ):
        client.force_login(admin)

        assert client.delete(f"{apis_url}shared-wiki/").status_code == 204
        assert not OpenAPIIntegrationConfig.objects.exists()

    def test_the_owner_deletes_their_api(
        self, client, owner, private_api, apis_url, integrations_url
    ):
        client.force_login(owner)

        assert client.delete(f"{apis_url}private-wiki/").status_code == 204
        assert not OpenAPIIntegrationConfig.objects.exists()


@both_apis
class TestPreview:
    def test_it_lists_the_operations_of_a_spec(self, client, owner, apis_url, integrations_url):
        client.force_login(owner)

        response = send(client, "post", f"{apis_url}preview/", {"spec": SPEC})

        assert response.status_code == 200, response.content
        assert response.json() == [
            {"id": "getPage", "tool_name": "get_page", "description": "Read a page."},
            {"id": "createPage", "tool_name": "create_page", "description": "Create a page."},
        ]

    def test_a_spec_whose_schemas_expand_too_far_is_a_400(
        self, client, owner, apis_url, integrations_url
    ):
        client.force_login(owner)
        levels = {
            f"L{level}": {
                "type": "object",
                "properties": {f"p{i}": {"$ref": f"#/components/schemas/L{level + 1}"} for i in range(10)},
            }
            for level in range(8)
        }
        spec = {
            **json.loads(SPEC),
            "paths": {"/big": {"get": {"operationId": "big", "parameters": [{"$ref": "#/components/schemas/L0"}]}}},
            "components": {"schemas": levels},
        }

        response = send(client, "post", f"{apis_url}preview/", {"spec": json.dumps(spec)})

        assert response.status_code == 400, response.content
        assert "expand too far" in str(response.json())

    def test_an_anonymous_user_cannot_preview_a_spec(self, client, apis_url, integrations_url):
        response = send(client, "post", f"{apis_url}preview/", {"spec": SPEC})

        assert response.status_code in (401, 403), response.content

    def test_a_spec_that_is_not_one_is_a_400(self, client, owner, apis_url, integrations_url):
        client.force_login(owner)

        response = send(client, "post", f"{apis_url}preview/", {"spec": "not a spec"})

        assert response.status_code == 400, response.content
