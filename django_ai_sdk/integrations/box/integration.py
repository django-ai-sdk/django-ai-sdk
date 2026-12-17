from __future__ import annotations

from django_ai_sdk.integrations.mcp.loader import MCPIntegration


class BoxIntegration(MCPIntegration):
    name = "box"
    label = "Box"
    category = "productivity"
    description = "Search, read and organize files stored in Box."
    homepage = "https://box.com"
    icon = "django_ai_sdk/integrations/box/icon.png"
    url = "https://mcp.box.com"
    auth = "oauth"
    default_tools = []
