from __future__ import annotations

from typing import TYPE_CHECKING, Any, Required, TypedDict

from asgiref.sync import async_to_sync, sync_to_async

from django_ai_sdk.errors import NotFound, UserError
from django_ai_sdk.integrations.base import is_superuser
from django_ai_sdk.integrations.mcp.models import MCPServerConfig
from django_ai_sdk.integrations.models import is_integration_name_taken
from django_ai_sdk.permissions import PermissionDenied

if TYPE_CHECKING:
    from django_ai_sdk.integrations.mcp.schemas import MCPServerAuth
    from django_ai_sdk.types import UserType


class MCPServerUpdateData(TypedDict, total=False):
    label: str
    hint: str
    url: str
    auth: MCPServerAuth
    token: str
    client_id: str
    client_secret: str
    scope: str
    tools: list[str]
    enabled: bool
    shared: bool


class MCPServerCreateData(MCPServerUpdateData, total=False):
    name: Required[str]


class MCPServerService:
    @classmethod
    async def list_for_user(cls, user: UserType) -> list[MCPServerConfig]:
        """The servers user may use: their own and the shared ones; superusers get all."""
        return [server async for server in MCPServerConfig.objects.usable_by(user).order_by("name")]

    @classmethod
    async def get(cls, name: str, user: UserType) -> MCPServerConfig:
        """The named server; NotFound if it doesn't exist or user may not use it."""
        server = await MCPServerConfig.objects.usable_by(user).filter(name=name).afirst()
        if server is None:
            raise NotFound(f"MCP server {name!r} not found")
        return server

    @classmethod
    async def create(cls, data: MCPServerCreateData, user: UserType) -> MCPServerConfig:
        """Add a server owned by user; only a superuser may share it."""
        if user is None or not user.is_authenticated:
            raise PermissionDenied("Only a signed-in user may add an MCP server")
        name = data["name"]
        if await sync_to_async(is_integration_name_taken)(name):
            raise UserError(f"{name!r} is already the name of another integration")
        server = MCPServerConfig(name=name, owner_id=user.pk)
        await cls.save_changes(server, data, user)
        return server

    @classmethod
    async def update(cls, name: str, data: MCPServerUpdateData, user: UserType) -> MCPServerConfig:
        """Change a server; a blank token or client secret keeps the stored one."""
        server = await cls.get(name, user)
        if not server.is_manageable_by(user):
            raise PermissionDenied(f"Not permitted to manage {name!r}")
        await cls.save_changes(server, data, user)
        return server

    @classmethod
    async def delete(cls, name: str, user: UserType) -> None:
        """Delete a server; only its owner or a superuser may."""
        server = await cls.get(name, user)
        if not server.is_manageable_by(user):
            raise PermissionDenied(f"Not permitted to manage {name!r}")
        await server.adelete()

    @staticmethod
    async def save_changes(
        server: MCPServerConfig, data: MCPServerUpdateData, user: UserType
    ) -> None:
        values: dict[str, Any] = {key: value for key, value in data.items() if key != "name"}
        shared = values.pop("shared", None)
        if shared is not None and shared != (server.owner_id is None):
            if not is_superuser(user):
                raise PermissionDenied("Only a superuser may change whether a server is shared")
            server.owner_id = None if shared or user is None else user.pk
        if token := values.pop("token", ""):
            server.set_token(token)
        if client_secret := values.pop("client_secret", ""):
            server.set_client_secret(client_secret)
        for field_name, value in values.items():
            setattr(server, field_name, value)
        await server.asave()


list_mcp_servers = async_to_sync(MCPServerService.list_for_user)
get_mcp_server = async_to_sync(MCPServerService.get)
create_mcp_server = async_to_sync(MCPServerService.create)
update_mcp_server = async_to_sync(MCPServerService.update)
delete_mcp_server = async_to_sync(MCPServerService.delete)
