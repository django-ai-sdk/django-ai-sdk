from __future__ import annotations

from django_ai_sdk.integrations.mcp.loader import MCPIntegration


class BoxIntegration(MCPIntegration):
    name = "box"
    label = "Box"
    category = "productivity"
    description = "Search, read and organize files stored in Box."
    homepage = "https://box.com"
    simple_icon = "box"
    url = "https://mcp.box.com"
    auth = "oauth"
    supports_client_registration = False
    default_tools = []
