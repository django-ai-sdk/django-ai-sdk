from __future__ import annotations

import json

import httpx2
import pytest
from django.core.exceptions import ValidationError
from django_ai_sdk.errors import UserError
from django_ai_sdk.integrations.base import IntegrationNotConnectable, IntegrationStatus
from django_ai_sdk.integrations.openapi import loader as loader_module
from django_ai_sdk.integrations.openapi.loader import OpenAPIIntegration
from django_ai_sdk.integrations.openapi.models import (
    OpenAPICredential,
    OpenAPIIntegrationConfig,
)
from django_ai_sdk.integrations.openapi.spec import operations, parse, tool_name
from django_ai_sdk.integrations.registry import get_all_integrations, reset_registry
from django_ai_sdk.integrations.services import IntegrationService

pytestmark = pytest.mark.django_db(transaction=True)

SPEC = {
    "openapi": "3.0.3",
    "info": {"title": "Wiki", "version": "1"},
    "servers": [{"url": "https://api.wiki.example"}],
    "paths": {
        "/pages/{pageId}": {
            "parameters": [{"name": "pageId", "in": "path", "schema": {"type": "string"}}],
            "get": {
                "operationId": "getPage",
                "summary": "Read a page.",
                "parameters": [
                    {"name": "format", "in": "query", "schema": {"type": "string"}},
                    {"name": "Authorization", "in": "header", "schema": {"type": "string"}},
                    {"name": "X-Version", "in": "header", "schema": {"type": "string"}},
                    {
                        "name": "X-Api-Version",
                        "in": "header",
                        "schema": {"type": "string", "default": "2025-09-03"},
                    },
                ],
            },
        },
        "/pages": {
            "post": {
                "operationId": "createPage",
                "summary": "Create a page.",
                "requestBody": {
                    "required": True,
                    "content": {
                        "application/json": {"schema": {"$ref": "#/components/schemas/Page"}}
                    },
                },
            }
        },
    },
    "components": {
        "schemas": {
            "Page": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "parent": {"$ref": "#/components/schemas/Page"},
                },
                "x-internal": True,
            }
        }
    },
}


@pytest.fixture(autouse=True)
def _clean_registry():
    reset_registry()
    yield
    reset_registry()


class Sent(list):
    """The requests the integration sent; `respond` sets how they are answered."""

    def __init__(self):
        super().__init__()
        self.answer = lambda request: httpx2.Response(200, json={"ok": True})

    def respond(self, answer):
        self.answer = answer


@pytest.fixture
def requests(monkeypatch):
    sent = Sent()

    def handler(request: httpx2.Request) -> httpx2.Response:
        sent.append(request)
        return sent.answer(request)

    real = httpx2.AsyncClient

    def client(*args, **kwargs):
        return real(*args, transport=httpx2.MockTransport(handler), **kwargs)

    monkeypatch.setattr(loader_module.httpx2, "AsyncClient", client)
    return sent


def config(**fields) -> OpenAPIIntegrationConfig:
    fields.setdefault("name", "wiki")
    fields.setdefault("label", "Wiki")
    fields.setdefault("spec", json.dumps(SPEC))
    row = OpenAPIIntegrationConfig(**fields)
    if "shared_key" not in fields:
        row.set_shared_key("s3cret")
    row.read_spec()
    return row


class TestSpec:
    def test_parses_json_and_yaml(self):
        assert parse(json.dumps(SPEC))["info"]["title"] == "Wiki"
        assert parse("openapi: 3.1.0\npaths: {}\n")["paths"] == {}

    @pytest.mark.parametrize(
        "text",
        ["", "{not json", '{"openapi": "3.0.0"}', '{"swagger": "2.0", "paths": {}}'],
    )
    def test_rejects_what_is_not_an_openapi_3_spec(self, text):
        with pytest.raises(UserError):
            parse(text)

    def test_tool_names(self):
        assert tool_name("getPage") == "get_page"
        assert tool_name("list-comments v2") == "list_comments_v2"

    def test_operations_with_parameters_and_body(self):
        ops = {op.tool_name: op for op in operations(SPEC)}

        assert set(ops) == {"get_page", "create_page"}
        schema = ops["get_page"].input_schema()
        assert set(schema["properties"]) == {
            "pageId",
            "format",
            "Authorization",
            "X-Version",
            "X-Api-Version",
        }
        assert schema["required"] == ["pageId"]
        body = ops["create_page"].input_schema()["properties"]["body"]
        assert body["properties"]["title"] == {"type": "string"}
        # Vendor keys are dropped, and a recursive $ref stops somewhere.
        assert "x-internal" not in body
        assert json.dumps(body).count('"title"') < 10

    def test_only_json_schema_formats_are_kept(self):
        body = {
            "type": "object",
            "properties": {
                "id": {"type": "string", "format": "uuid"},
                "size": {"type": "integer", "format": "int32"},
                "meta": {"type": "string", "format": "json"},
                "format": {"type": "string"},
            },
        }
        spec = {
            "openapi": "3.0.0",
            "paths": {
                "/pages": {
                    "post": {
                        "operationId": "createPage",
                        "requestBody": {"content": {"application/json": {"schema": body}}},
                    }
                }
            },
        }

        [op] = operations(spec)

        assert op.input_schema()["properties"]["body"]["properties"] == {
            "id": {"type": "string", "format": "uuid"},
            "size": {"type": "integer"},
            "meta": {"type": "string"},
            "format": {"type": "string"},
        }

    def test_allowed_operations(self):
        assert [op.tool_name for op in operations(SPEC, ["createPage"])] == ["create_page"]
        assert [op.tool_name for op in operations(SPEC, ["create_page"])] == ["create_page"]


class TestSave:
    @pytest.mark.parametrize(
        ("fields", "message"),
        [
            ({"spec": "nope"}, "has no `paths`"),
            ({"spec": "a: [unclosed"}, "neither valid JSON nor YAML"),
            ({"operations": ["unknown"]}, "none of the chosen operations"),
            ({"base_url": "http://api.wiki.example"}, "https"),
            ({"base_url": "https://localhost/api"}, "local/internal"),
            (
                {"spec": json.dumps({**SPEC, "servers": [{"url": "https://127.0.0.1"}]})},
                "non-public",
            ),
        ],
    )
    def test_a_spec_that_cannot_work_is_refused(self, fields, message):
        row = OpenAPIIntegrationConfig(**{"name": "wiki", "spec": json.dumps(SPEC), **fields})
        with pytest.raises(ValidationError, match=message):
            row.clean()
        with pytest.raises(UserError, match=message):
            row.save()
        assert not OpenAPIIntegrationConfig.objects.exists()

    def test_save_stores_the_tools_and_the_address(self):
        row = OpenAPIIntegrationConfig(name="wiki", spec=json.dumps(SPEC))
        row.save()
        row.refresh_from_db()

        assert row.base_url == ""
        assert row.server == "https://api.wiki.example"
        assert [op["id"] for op in row.tools] == ["getPage", "createPage"]

    def test_a_new_spec_brings_its_own_server(self):
        row = OpenAPIIntegrationConfig(name="wiki", spec=json.dumps(SPEC))
        row.save()

        row.spec = json.dumps({**SPEC, "servers": [{"url": "https://v2.wiki.example"}]})
        row.save()

        assert row.server == "https://v2.wiki.example"

    async def test_needs_setup_without_a_shared_key(self):
        for row, message in [
            (config(key_mode="shared", shared_key=""), "shared key"),
        ]:
            integration = row.to_integration()
            assert message in integration.detail
            assert await integration.get_status() == IntegrationStatus.DISCONNECTED
            assert await integration.get_tools() == []


class TestCalls:
    async def test_builds_the_request(self, requests):
        row = config(key_prefix="Bearer ", headers={"X-Version": "2"})
        tools = {tool.name: tool for tool in await row.to_integration().get_tools()}

        result = await tools["get_page"].async_function(
            pageId="a/b", format="md", Authorization="from-the-model", **{"X-Version": "9"}
        )

        assert json.loads(result) == {"ok": True}
        request = requests[0]
        assert request.method == "GET"
        assert str(request.url) == "https://api.wiki.example/pages/a%2Fb?format=md"
        # The key wins over a header the model tried to set.
        assert request.headers["Authorization"] == "Bearer s3cret"
        assert request.headers["X-Version"] == "2"

        await tools["create_page"].async_function(body={"title": "New"})
        assert requests[1].method == "POST"
        assert json.loads(requests[1].content) == {"title": "New"}

    async def test_a_parameter_left_out_goes_with_its_default(self, requests):
        tools = {tool.name: tool for tool in await config().to_integration().get_tools()}

        await tools["get_page"].async_function(pageId="1")
        await tools["get_page"].async_function(pageId="1", **{"X-Api-Version": "2026-01-01"})

        assert requests[0].headers["X-Api-Version"] == "2025-09-03"
        assert requests[1].headers["X-Api-Version"] == "2026-01-01"
        assert "X-Version" not in requests[0].headers

    async def test_key_in_the_query(self, requests):
        row = config(key_location="query", key_name="api_key", key_prefix="")
        tool = (await row.to_integration().get_tools())[0]
        await tool.async_function(pageId="1")
        assert requests[0].url.params["api_key"] == "s3cret"

    async def test_errors_come_back_readable(self, requests):
        requests.respond(lambda request: httpx2.Response(404, text="no such page"))
        tool = (await config().to_integration().get_tools())[0]

        result = json.loads(await tool.async_function(pageId="1"))

        assert "404" in result["error"]
        assert result["detail"] == "no such page"

    @pytest.mark.parametrize("value", ["..", ".", ""])
    async def test_a_path_value_cannot_leave_its_path(self, requests, value):
        tool = (await config().to_integration().get_tools())[0]

        result = json.loads(await tool.async_function(pageId=value))

        assert "pageId" in result["error"]
        assert requests == []


class TestPerUserKeys:
    async def test_connect_stores_an_encrypted_key(self, django_user_model, requests):
        user = await django_user_model.objects.acreate(email="ann@example.com")
        integration = config(key_mode="per_user", shared_key="").to_integration()

        assert integration.connect_kind == "api_key"
        assert await integration.get_status(user) == IntegrationStatus.DISCONNECTED
        assert await integration.get_tools(user) == []
        with pytest.raises(IntegrationNotConnectable):
            await integration.connect(user, credential=" ")

        await integration.connect(user, credential="ann-key")

        stored = await OpenAPICredential.objects.aget(user=user, integration_name="wiki")
        assert stored.key != "ann-key"
        assert stored.get_key() == "ann-key"
        assert await integration.get_status(user) == IntegrationStatus.ACTIVE
        tool = (await integration.get_tools(user))[0]
        await tool.async_function(pageId="1")
        assert requests[0].headers["Authorization"] == "Bearer ann-key"

        assert await integration.disconnect(user) is True
        assert await integration.get_status(user) == IntegrationStatus.DISCONNECTED

    async def test_a_shared_key_integration_takes_no_personal_key(self, django_user_model):
        user = await django_user_model.objects.acreate(email="bob@example.com")
        with pytest.raises(IntegrationNotConnectable):
            await config().to_integration().connect(user, credential="x")


class TestRegistry:
    async def test_enabled_rows_are_integrations(self):
        row = config()
        await row.asave()
        off = config(name="off", enabled=False)
        await off.asave()

        integrations = await get_all_integrations()

        assert isinstance(integrations["wiki"], OpenAPIIntegration)
        assert "off" not in integrations

    async def test_saving_refreshes_the_registry(self):
        row = config()
        await row.asave()
        assert (await get_all_integrations())["wiki"].label == "Wiki"

        row.label = "Team wiki"
        await row.asave()

        assert (await get_all_integrations())["wiki"].label == "Team wiki"


class TestService:
    async def test_a_key_only_goes_to_an_api_key_integration(self, django_user_model, monkeypatch):
        user = await django_user_model.objects.acreate(email="cy@example.com", is_staff=True)
        await config(key_mode="per_user", shared_key="").asave()

        async def allowed(*args, **kwargs):
            return True

        monkeypatch.setattr(OpenAPIIntegration, "has_perms", allowed)

        result = await IntegrationService.connect(
            "wiki", user, request=None, redirect_uri="", credential="cy-key"
        )

        assert result == {"connected": True}
        assert await OpenAPICredential.objects.filter(user=user).aexists()


class TestConnectEndpoints:
    @pytest.fixture
    def person(self, django_user_model, monkeypatch):
        async def allowed(*args, **kwargs):
            return True

        monkeypatch.setattr(OpenAPIIntegration, "has_perms", allowed)
        return django_user_model.objects.create(email="dee@example.com")

    @pytest.mark.parametrize(
        "url", ["/api/integrations/wiki/connect", "/drf/integrations/wiki/connect/"]
    )
    def test_a_pasted_key_connects(self, client, person, url):
        config(key_mode="per_user", shared_key="").save()
        client.force_login(person)

        response = client.post(url, {"key": "dee-key"}, content_type="application/json")

        assert response.status_code == 200, response.content
        assert response.json()["connected"] is True
        assert response.json()["redirect_url"] is None
        assert OpenAPICredential.objects.get(user=person).get_key() == "dee-key"

    def test_without_a_key_it_says_so(self, client, person):
        config(key_mode="per_user", shared_key="").save()
        client.force_login(person)

        response = client.post(
            "/api/integrations/wiki/connect", {}, content_type="application/json"
        )

        assert response.status_code == 400
        assert not OpenAPICredential.objects.exists()
