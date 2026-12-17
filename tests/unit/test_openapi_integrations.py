from __future__ import annotations

import asyncio
import json
import logging
import socket
import time

import httpx2
import pytest
from django.core.exceptions import ValidationError
from django_ai_sdk.errors import UserError
from django_ai_sdk.integrations.base import IntegrationStatus
from django_ai_sdk.integrations.mcp.models import MCPServerConfig
from django_ai_sdk.integrations.models import is_integration_name_taken
from django_ai_sdk.integrations.openapi import loader as loader_module
from django_ai_sdk.integrations.openapi import models as models_module
from django_ai_sdk.integrations.openapi.loader import (
    MAX_RESPONSE_CHARS,
    TRUNCATED,
    OpenAPIIntegration,
)
from django_ai_sdk.integrations.openapi.models import (
    OpenAPIIntegrationConfig,
)
from django_ai_sdk.integrations.openapi.spec import (
    BEARER,
    MAX_SPEC_LENGTH,
    KeyPlacement,
    read_key_placement,
    get_operation_summaries,
    get_operations,
    parse_spec,
    to_tool_name,
)
from django_ai_sdk.integrations.registry import get_all_integrations, reset_registry

pytestmark = [pytest.mark.django_db(transaction=True), pytest.mark.usefixtures("public_dns")]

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


def answer_dns(monkeypatch, *addresses):
    """Each lookup answers with the next address; the last one stays."""
    answers = list(addresses)

    def getaddrinfo(*args, **kwargs):
        address = answers.pop(0) if len(answers) > 1 else answers[0]
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (address, 0))]

    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)


def no_dns(monkeypatch):
    def getaddrinfo(*args, **kwargs):
        raise socket.gaierror("no answer")

    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)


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
        self.clients: list[httpx2.AsyncClient] = []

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
        sent.clients.append(real(*args, transport=httpx2.MockTransport(handler), **kwargs))
        return sent.clients[-1]

    monkeypatch.setattr(loader_module.httpx2, "AsyncClient", client)
    return sent


def config(**fields) -> OpenAPIIntegrationConfig:
    fields.setdefault("name", "wiki")
    fields.setdefault("label", "Wiki")
    fields.setdefault("spec", json.dumps(SPEC))
    row = OpenAPIIntegrationConfig(**fields)
    if "key" not in fields:
        row.set_key("s3cret")
    row.validate_spec()
    return row


class TestSpec:
    def test_parses_json_and_yaml(self):
        assert parse_spec(json.dumps(SPEC))["info"]["title"] == "Wiki"
        assert parse_spec("openapi: 3.1.0\npaths: {}\n")["paths"] == {}

    @pytest.mark.parametrize(
        "text",
        ["", "{not json", '{"openapi": "3.0.0"}', '{"swagger": "2.0", "paths": {}}'],
    )
    def test_rejects_what_is_not_an_openapi_3_spec(self, text):
        with pytest.raises(UserError):
            parse_spec(text)

    def test_tool_names(self):
        assert to_tool_name("getPage") == "get_page"
        assert to_tool_name("list-comments v2") == "list_comments_v2"

    def test_operations_with_parameters_and_body(self):
        ops = {operation.tool_name: operation for operation in get_operations(SPEC)}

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

        [op] = get_operations(spec)

        assert op.input_schema()["properties"]["body"]["properties"] == {
            "id": {"type": "string", "format": "uuid"},
            "size": {"type": "integer"},
            "meta": {"type": "string"},
            "format": {"type": "string"},
        }

    def test_schemas_that_expand_too_far_are_refused(self):
        levels = {
            f"L{level}": {
                "type": "object",
                "properties": {f"p{i}": {"$ref": f"#/components/schemas/L{level + 1}"} for i in range(10)},
            }
            for level in range(8)
        }
        spec = {
            **SPEC,
            "paths": {
                "/big": {
                    "post": {
                        "operationId": "big",
                        "requestBody": {
                            "content": {
                                "application/json": {"schema": {"$ref": "#/components/schemas/L0"}}
                            }
                        },
                    }
                }
            },
            "components": {"schemas": levels},
        }
        start = time.monotonic()
        with pytest.raises(UserError, match="'big' expand too far"):
            OpenAPIIntegrationConfig(name="big", spec=json.dumps(spec)).save()
        assert time.monotonic() - start < 2

    def test_a_schema_that_is_not_an_object_still_gives_a_tool(self):
        spec = {
            **SPEC,
            "paths": {
                "/pages/{pageId}": {
                    "put": {
                        "operationId": "putPage",
                        "parameters": [{"name": "pageId", "in": "path", "schema": "string"}],
                        "requestBody": {"content": {"application/json": {"schema": ["no"]}}},
                    }
                }
            },
        }
        (op,) = get_operations(spec)
        assert op.input_schema()["properties"] == {
            "pageId": {"type": "string"},
            "body": {"type": "object"},
        }

    def test_summaries_match_the_operations(self):
        spec = parse_spec(json.dumps(SPEC))

        summaries = get_operation_summaries(spec)

        assert [(s.id, s.tool_name, s.description) for s in summaries] == [
            (op.id, op.tool_name, op.description) for op in get_operations(spec)
        ]

    def test_allowed_operations(self):
        assert [operation.tool_name for operation in get_operations(SPEC, ["createPage"])] == ["create_page"]
        assert [operation.tool_name for operation in get_operations(SPEC, ["create_page"])] == ["create_page"]


class TestKeyPlacement:
    @pytest.mark.parametrize(
        ("schemes", "security", "expected"),
        [
            ({}, None, BEARER),
            (
                {"k": {"type": "apiKey", "in": "header", "name": "X-Key"}},
                None,
                KeyPlacement("header", "X-Key"),
            ),
            (
                {"b": {"type": "http", "scheme": "basic"}},
                None,
                KeyPlacement("header", "Authorization", "Basic ", is_basic_auth=True),
            ),
            ({"o": {"type": "oauth2"}}, None, BEARER),
            (
                {
                    "q": {"type": "apiKey", "in": "query", "name": "key"},
                    "h": {"type": "apiKey", "in": "header", "name": "X-Key"},
                },
                [{"h": []}],
                KeyPlacement("header", "X-Key"),
            ),
            ({"c": {"type": "apiKey", "in": "cookie", "name": "sid"}}, None, BEARER),
        ],
    )
    def test_from_the_security_schemes(self, schemes, security, expected):
        spec = {"components": {"securitySchemes": schemes}}
        if security:
            spec["security"] = security
        assert read_key_placement(spec) == expected


class TestSave:
    @pytest.mark.parametrize(
        ("fields", "message"),
        [
            ({"spec": "nope"}, "has no `paths`"),
            ({"spec": "a: [unclosed"}, "neither valid JSON nor YAML"),
            ({"spec": json.dumps(SPEC) + " " * MAX_SPEC_LENGTH}, "longer than"),
            ({"operations": ["unknown"]}, "none of the chosen operations"),
            ({"operations": [1]}, "by id"),
            ({"operations": "getPage"}, "by id"),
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

    def test_a_host_that_does_not_resolve_is_refused(self, monkeypatch):
        no_dns(monkeypatch)
        row = OpenAPIIntegrationConfig(name="wiki", spec=json.dumps(SPEC))
        with pytest.raises(ValidationError, match="can't be resolved"):
            row.clean()
        with pytest.raises(UserError, match="can't be resolved"):
            row.save()
        assert not OpenAPIIntegrationConfig.objects.exists()

    def test_a_row_whose_host_stopped_resolving_can_still_be_changed(self, monkeypatch):
        row = OpenAPIIntegrationConfig(name="wiki", spec=json.dumps(SPEC))
        row.save()
        no_dns(monkeypatch)

        row.enabled = False
        row.label = "Gone"
        row.set_key("rotated")
        row.clean()
        row.save()
        row.refresh_from_db()
        assert (row.enabled, row.label, row.get_key()) == (False, "Gone", "rotated")

        row.base_url = "https://elsewhere.wiki.example"
        with pytest.raises(ValidationError, match="can't be resolved"):
            row.clean()
        with pytest.raises(UserError, match="can't be resolved"):
            row.save()
        row.base_url = ""
        row.spec = json.dumps({**SPEC, "servers": [{"url": "https://v2.wiki.example"}]})
        with pytest.raises(UserError, match="can't be resolved"):
            row.save()

    def test_a_host_that_resolves_to_a_private_address_is_refused(self, monkeypatch):
        answer_dns(monkeypatch, "10.0.0.5")
        row = OpenAPIIntegrationConfig(name="wiki", spec=json.dumps(SPEC))
        with pytest.raises(UserError, match="non-public"):
            row.save()
        assert not OpenAPIIntegrationConfig.objects.exists()

    def test_the_spec_gives_the_tools_the_address_and_the_key_placement(self):
        row = OpenAPIIntegrationConfig(name="wiki", spec=json.dumps(SPEC))
        row.save()
        row.refresh_from_db()
        assert row.base_url == ""
        assert row.get_base_url() == "https://api.wiki.example"
        assert [operation.id for operation in row.get_operations()] == ["getPage", "createPage"]
        assert row.get_key_placement() == BEARER

        row.spec = json.dumps({**SPEC, "servers": [{"url": "https://v2.wiki.example"}]})
        row.save()

        assert row.get_base_url() == "https://v2.wiki.example"

    def test_the_spec_is_parsed_once_per_text(self, monkeypatch):
        row = OpenAPIIntegrationConfig(name="wiki", spec=json.dumps(SPEC))
        parsed = []
        monkeypatch.setattr(
            models_module, "parse_spec", lambda text: parsed.append(text) or parse_spec(text)
        )

        row.validate_spec()
        row.to_integration()
        row.spec = json.dumps({**SPEC, "servers": [{"url": "https://v2.wiki.example"}]})

        assert row.get_base_url() == "https://v2.wiki.example"
        assert len(parsed) == 2

    def test_a_name_another_integration_uses_is_refused(self):
        MCPServerConfig.objects.create(name="wiki", url="https://mcp.wiki.example/mcp")
        with pytest.raises(ValidationError, match="another integration"):
            config().clean()

        row = config(name="docs")
        row.save()
        row.clean()
        assert is_integration_name_taken("docs")

    async def test_needs_setup_with_a_bad_spec(self):
        bad_spec = config()
        bad_spec.spec = "nope"
        bad_operations = config()
        bad_operations.operations = [{"id": "getPage"}]
        bad_key = config()
        bad_key.key = "sealed-with-another-secret-key"
        for row, message in [
            (bad_spec, "has no `paths`"),
            (bad_operations, "by id"),
            (bad_key, "can't be decrypted"),
        ]:
            integration = row.to_integration()
            assert message in integration.detail
            assert await integration.get_status() == IntegrationStatus.DISCONNECTED
            assert await integration.get_tools() == []


class TestCalls:
    async def test_builds_the_request(self, requests):
        row = config()
        tools = {tool.name: tool for tool in await row.to_integration().get_tools()}

        result = await tools["get_page"].async_function(
            pageId="a/b", format="md", Authorization="from-the-model"
        )

        assert json.loads(result) == {"ok": True}
        request = requests[0]
        assert request.method == "GET"
        assert str(request.url) == "https://93.184.216.34/pages/a%2Fb?format=md"
        assert request.headers["Host"] == "api.wiki.example"
        assert request.extensions["sni_hostname"] == "api.wiki.example"
        assert request.headers["Authorization"] == "Bearer s3cret"

        await tools["create_page"].async_function(body={"title": "New"})
        assert requests[1].method == "POST"
        assert json.loads(requests[1].content) == {"title": "New"}

    async def test_a_parameter_left_out_goes_with_its_default(self, requests):
        tools = {tool.name: tool for tool in await config().to_integration().get_tools()}

        await tools["get_page"].async_function(pageId="1")
        await tools["get_page"].async_function(pageId="1", **{"X-Api-Version": "2026-01-01"})

        assert requests[0].headers["X-Api-Version"] == "2025-09-03"
        assert requests[1].headers["X-Api-Version"] == "2026-01-01"

    @pytest.mark.parametrize(
        ("schemes", "location", "name", "sent"),
        [
            ({}, "header", "Authorization", "Bearer me:pw"),
            (
                {"q": {"type": "apiKey", "in": "query", "name": "api_key"}},
                "query",
                "api_key",
                "me:pw",
            ),
            ({"b": {"type": "http", "scheme": "basic"}}, "header", "Authorization", "Basic bWU6cHc="),
            ({"h": {"type": "apiKey", "in": "header", "name": "X-Key"}}, "header", "X-Key", "me:pw"),
        ],
        ids=["bearer", "query", "basic", "header"],
    )
    async def test_where_the_key_goes(self, requests, schemes, location, name, sent):
        spec = {**SPEC, "components": {**SPEC["components"], "securitySchemes": schemes}}
        row = config(spec=json.dumps(spec))
        row.set_key("me:pw")
        tool = (await row.to_integration().get_tools())[0]
        await tool.async_function(pageId="1")
        request = requests[0]
        carried = request.url.params if location == "query" else request.headers
        assert carried[name] == sent

    async def test_errors_come_back_readable(self, requests):
        requests.respond(lambda request: httpx2.Response(404, text="no such page"))
        tool = (await config().to_integration().get_tools())[0]

        result = json.loads(await tool.async_function(pageId="1"))

        assert "404" in result["error"]
        assert result["detail"] == "no such page"

    async def test_an_api_that_cannot_be_reached_is_reported(self, requests):
        def fail(request):
            raise httpx2.ConnectError("refused", request=request)

        requests.respond(fail)
        tool = (await config().to_integration().get_tools())[0]

        result = json.loads(await tool.async_function(pageId="1"))

        assert result == {"error": "Wiki could not be reached."}

    @pytest.mark.parametrize(("status", "level"), [(404, logging.INFO), (503, logging.WARNING)])
    async def test_a_refused_request_is_logged_without_body_or_key(
        self, requests, caplog, status, level
    ):
        requests.respond(lambda request: httpx2.Response(status, text="secret body"))
        tool = (await config().to_integration().get_tools())[0]

        with caplog.at_level(logging.INFO, logger=loader_module.__name__):
            await tool.async_function(pageId="1")

        assert [(r.levelno, r.getMessage()) for r in caplog.records] == [
            (level, f"[wiki] get_page answered {status}")
        ]

    async def test_calls_share_one_client_until_reconnect(self, requests):
        integration = config().to_integration()
        tool = (await integration.get_tools())[0]

        await tool.async_function(pageId="1")
        await tool.async_function(pageId="2")
        assert len(requests) == 2
        assert len(requests.clients) == 1

        await integration.reconnect()
        assert requests.clients[0].is_closed
        await tool.async_function(pageId="3")
        assert len(requests.clients) == 2

    def test_each_event_loop_gets_its_own_client(self, requests):
        integration = config().to_integration()
        tool = asyncio.run(integration.get_tools())[0]

        first = asyncio.run(tool.async_function(pageId="1"))
        second = asyncio.run(tool.async_function(pageId="2"))

        assert json.loads(first) == json.loads(second) == {"ok": True}
        assert len(requests.clients) == 2

    async def test_an_empty_answer_reads_as_ok(self, requests):
        requests.respond(lambda request: httpx2.Response(204))
        tool = (await config().to_integration().get_tools())[0]

        assert json.loads(await tool.async_function(pageId="1")) == {"status": "ok"}

    async def test_an_open_api_is_called_without_a_key(self, requests):
        row = config(key="")
        tool = (await row.to_integration().get_tools())[0]

        await tool.async_function(pageId="1")

        assert "Authorization" not in requests[0].headers

    async def test_a_long_answer_is_cut(self, requests):
        requests.respond(lambda request: httpx2.Response(200, text="x" * (MAX_RESPONSE_CHARS + 50)))
        tool = (await config().to_integration().get_tools())[0]

        result = await tool.async_function(pageId="1")

        assert result == "x" * MAX_RESPONSE_CHARS + TRUNCATED

    async def test_a_host_that_stops_resolving_is_not_called(self, requests, monkeypatch):
        tool = (await config().to_integration().get_tools())[0]
        no_dns(monkeypatch)

        result = json.loads(await tool.async_function(pageId="1"))

        assert result == {"error": "Wiki could not be reached."}
        assert requests == []

    async def test_a_host_that_turns_private_is_not_called(self, requests, monkeypatch, caplog):
        tool = (await config().to_integration().get_tools())[0]
        answer_dns(monkeypatch, "10.0.0.5")

        with caplog.at_level(logging.WARNING, logger=loader_module.__name__):
            result = await tool.async_function(pageId="1")

        assert json.loads(result) == {"error": "Wiki could not be reached."}
        assert "10.0.0.5" not in result
        assert "[wiki]" in caplog.text
        assert "10.0.0.5" in caplog.text
        assert requests == []

    async def test_the_call_goes_to_the_checked_address(self, requests, monkeypatch):
        tool = (await config().to_integration().get_tools())[0]
        answer_dns(monkeypatch, "93.184.216.34", "10.0.0.5")

        await tool.async_function(pageId="1")

        assert requests[0].url.host == "93.184.216.34"
        assert requests[0].headers["Host"] == "api.wiki.example"
        assert requests[0].extensions["sni_hostname"] == "api.wiki.example"

    @pytest.mark.parametrize("value", ["..", ".", ""])
    async def test_a_path_value_cannot_leave_its_path(self, requests, value):
        tool = (await config().to_integration().get_tools())[0]

        result = json.loads(await tool.async_function(pageId=value))

        assert "pageId" in result["error"]
        assert requests == []


class TestRegistry:
    async def test_enabled_rows_are_integrations(self):
        row = config()
        await row.asave()
        off = config(name="off", enabled=False)
        await off.asave()

        integrations = await get_all_integrations()

        assert isinstance(integrations["wiki"], OpenAPIIntegration)
        assert "off" not in integrations

    async def test_a_row_with_a_bad_spec_leaves_the_others(self):
        await config().asave()
        broken = config(name="broken")
        await broken.asave()
        await OpenAPIIntegrationConfig.objects.filter(pk=broken.pk).aupdate(spec="nope")
        reset_registry()

        integrations = await get_all_integrations()

        assert integrations["wiki"].detail is None
        assert "has no `paths`" in integrations["broken"].detail

    async def test_saving_refreshes_the_registry(self):
        row = config()
        await row.asave()
        assert (await get_all_integrations())["wiki"].label == "Wiki"

        row.label = "Team wiki"
        await row.asave()

        assert (await get_all_integrations())["wiki"].label == "Team wiki"
