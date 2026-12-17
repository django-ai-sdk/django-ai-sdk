from __future__ import annotations

from typing import TYPE_CHECKING, Required, TypedDict

from asgiref.sync import async_to_sync

from django_ai_sdk.integrations.mcp.models import MCPServerConfig
from django_ai_sdk.integrations.rows import UserOwnedRowService

if TYPE_CHECKING:
    from django_ai_sdk.integrations.mcp.schemas import MCPServerAuth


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


class MCPServerService(UserOwnedRowService[MCPServerConfig]):
    model = MCPServerConfig
    secrets = {"token": "set_token", "client_secret": "set_client_secret"}


list_mcp_servers = async_to_sync(MCPServerService.list_for_user)
get_mcp_server = async_to_sync(MCPServerService.get)
create_mcp_server = async_to_sync(MCPServerService.create)
update_mcp_server = async_to_sync(MCPServerService.update)
delete_mcp_server = async_to_sync(MCPServerService.delete)
