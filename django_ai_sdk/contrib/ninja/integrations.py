from __future__ import annotations

import asyncio
from collections.abc import Collection
from typing import TYPE_CHECKING, Any, cast

from django.apps import apps
from django.http import HttpRequest
from ninja import Router

from django_ai_sdk.contrib.ninja.routing import ApiRouter
from django_ai_sdk.contrib.ninja.schemas import (
    CompleteIn,
    ConnectIn,
    ConnectOut,
    DetailOut,
    StatusOut,
    ToolsIn,
    ToolsOut,
)
from django_ai_sdk.errors import NotFound
from django_ai_sdk.integrations.mcp.schemas import (
    MCPServerCreateIn,
    MCPServerOut,
    MCPServerUpdateIn,
)
from django_ai_sdk.integrations.mcp.servers import (
    MCPServerCreateData,
    MCPServerService,
    MCPServerUpdateData,
)
from django_ai_sdk.integrations.openapi.schemas import (
    OpenAPIIntegrationCreateIn,
    OpenAPIIntegrationOut,
    OpenAPIIntegrationUpdateIn,
    OpenAPIOperationOut,
    OpenAPISpecIn,
)
from django_ai_sdk.integrations.openapi.services import OpenAPIIntegrationService
from django_ai_sdk.integrations.schemas import IntegrationOut
from django_ai_sdk.integrations.services import IntegrationService, get_oauth_callback_url
from django_ai_sdk.views.schemas import ErrorResponse

if TYPE_CHECKING:
    from django_ai_sdk.integrations.openapi.models import OpenAPIIntegrationConfig
    from django_ai_sdk.types import UserType

routes = ApiRouter()
mcp_server_routes = ApiRouter()
openapi_routes = ApiRouter()


@routes.get("/", response=list[IntegrationOut])
async def list_integrations(request: HttpRequest) -> Any:
    """Every integration this user may use, with its real current status."""
    return await IntegrationService.list_for_user(request.user)


@routes.post("/{name}/connect", response={200: ConnectOut, 502: ErrorResponse})
async def connect_integration(
    request: HttpRequest, name: str, payload: ConnectIn | None = None
) -> Any:
    """Return the OAuth URL to navigate to, or store an api_key integration's key."""
    result = await IntegrationService.connect(
        name,
        request.user,
        request=request,
        redirect_uri=get_oauth_callback_url(request, name),
        return_url=payload.return_url if payload else "",
        credential=payload.key if payload else None,
    )
    if result is None:
        raise NotFound("Unknown integration")
    return ConnectOut(
        redirect_url=result.get("redirect_url"), connected=bool(result.get("connected"))
    )


@routes.put("/{name}/tools", response=ToolsOut)
async def set_integration_tools(request: HttpRequest, name: str, payload: ToolsIn) -> Any:
    """Save the tools the caller chose; an empty list means every tool."""
    tools = await IntegrationService.set_tools(name, request.user, payload.tools)
    if tools is None:
        raise NotFound("Unknown integration")
    return ToolsOut(tools=tools)


@routes.post("/{name}/complete", response=StatusOut)
async def complete_integration(request: HttpRequest, name: str, payload: CompleteIn) -> Any:
    """Finish a connect begun in this session with the code the provider sent to return_url."""
    status = await IntegrationService.complete(
        name, request.user, request=request, code=payload.code, state=payload.state
    )
    if status is None:
        raise NotFound("Unknown integration")
    return StatusOut(status=status)


@routes.post("/{name}/disconnect", response=DetailOut)
async def disconnect_integration(request: HttpRequest, name: str) -> Any:
    """Drop the user's stored connection/credential."""
    deleted = await IntegrationService.disconnect(name, request.user)
    if deleted is None:
        raise NotFound("Unknown integration")
    if not deleted:
        raise NotFound("Not connected")
    return DetailOut(detail=f"Disconnected {name}")


@routes.post("/{name}/reconnect", response=StatusOut)
async def reconnect_integration(request: HttpRequest, name: str) -> Any:
    """Force a fresh connection attempt and return the real status."""
    status = await IntegrationService.reconnect(name, request.user)
    if status is None:
        raise NotFound("Unknown integration")
    return StatusOut(status=status)


@mcp_server_routes.get("/mcp-servers/", response=list[MCPServerOut])
async def list_mcp_servers(request: HttpRequest) -> Any:
    """The caller's MCP servers and the shared ones."""
    servers = await MCPServerService.list_for_user(request.user)
    return [MCPServerOut.from_server(server, request.user) for server in servers]


@mcp_server_routes.post("/mcp-servers/", response={201: MCPServerOut})
async def create_mcp_server(request: HttpRequest, payload: MCPServerCreateIn) -> Any:
    """Add an MCP server owned by the caller; only a superuser may share it."""
    server = await MCPServerService.create(
        cast("MCPServerCreateData", payload.model_dump()), request.user
    )
    return 201, MCPServerOut.from_server(server, request.user)


@mcp_server_routes.get("/mcp-servers/{name}/", response=MCPServerOut)
async def get_mcp_server(request: HttpRequest, name: str) -> Any:
    """One MCP server the caller may use."""
    server = await MCPServerService.get(name, request.user)
    return MCPServerOut.from_server(server, request.user)


@mcp_server_routes.patch("/mcp-servers/{name}/", response=MCPServerOut)
async def update_mcp_server(request: HttpRequest, name: str, payload: MCPServerUpdateIn) -> Any:
    """Change an MCP server; a blank token or client secret keeps the stored one."""
    server = await MCPServerService.update(
        name, cast("MCPServerUpdateData", payload.model_dump(exclude_unset=True)), request.user
    )
    return MCPServerOut.from_server(server, request.user)


@mcp_server_routes.delete("/mcp-servers/{name}/", response={204: None})
async def delete_mcp_server(request: HttpRequest, name: str) -> Any:
    """Delete an MCP server the caller owns, or a shared one as a superuser."""
    await MCPServerService.delete(name, request.user)
    return 204, None


@openapi_routes.get("/apis/", response=list[OpenAPIIntegrationOut])
async def list_openapi_integrations(request: HttpRequest) -> Any:
    """The caller's APIs and the shared ones."""
    configs = await OpenAPIIntegrationService.list_for_user(request.user)
    return [await get_openapi_integration_out(config, request.user) for config in configs]


@openapi_routes.post("/apis/", response={201: OpenAPIIntegrationOut})
async def create_openapi_integration(
    request: HttpRequest, payload: OpenAPIIntegrationCreateIn
) -> Any:
    """Add an API owned by the caller; only a superuser may share it."""
    config = await OpenAPIIntegrationService.create(payload.model_dump(), request.user)
    return 201, await get_openapi_integration_out(config, request.user)


@openapi_routes.post("/apis/preview/", response=list[OpenAPIOperationOut])
async def preview_openapi_spec(request: HttpRequest, payload: OpenAPISpecIn) -> Any:
    """The operations of a spec, to choose from before saving it."""
    return await OpenAPIIntegrationService.preview(payload.spec, request.user)


@openapi_routes.get("/apis/{name}/", response=OpenAPIIntegrationOut)
async def get_openapi_integration(request: HttpRequest, name: str) -> Any:
    """One API the caller may use."""
    config = await OpenAPIIntegrationService.get(name, request.user)
    return await get_openapi_integration_out(config, request.user)


@openapi_routes.patch("/apis/{name}/", response=OpenAPIIntegrationOut)
async def update_openapi_integration(
    request: HttpRequest, name: str, payload: OpenAPIIntegrationUpdateIn
) -> Any:
    """Change an API; a blank shared key keeps the stored one."""
    config = await OpenAPIIntegrationService.update(
        name, payload.model_dump(exclude_unset=True), request.user
    )
    return await get_openapi_integration_out(config, request.user)


@openapi_routes.delete("/apis/{name}/", response={204: None})
async def delete_openapi_integration(request: HttpRequest, name: str) -> Any:
    """Delete an API the caller owns, or any as a superuser."""
    await OpenAPIIntegrationService.delete(name, request.user)
    return 204, None


async def get_openapi_integration_out(
    config: OpenAPIIntegrationConfig, user: UserType
) -> OpenAPIIntegrationOut:
    """The row as the API returns it; the spec is parsed in a thread."""
    return await asyncio.to_thread(OpenAPIIntegrationOut.from_config, config, user)


def get_integrations_router(*, exclude: Collection[str] = (), **router_kwargs: Any) -> Router:
    """A new Router with the integration endpoints; mount with
    ``api.add_router("/integrations", ...)``."""
    tables = [routes]
    if apps.is_installed("django_ai_sdk.integrations.mcp"):
        tables.append(mcp_server_routes)
    if apps.is_installed("django_ai_sdk.integrations.openapi"):
        tables.append(openapi_routes)
    return ApiRouter(*tables).build(exclude=exclude, **router_kwargs)
