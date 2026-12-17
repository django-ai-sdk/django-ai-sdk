from __future__ import annotations

from django_ai_sdk.integrations.mcp.loader import MCPIntegration


class IntercomIntegration(MCPIntegration):
    name = "intercom"
    label = "Intercom"
    category = "sales"
    description = "Search Intercom conversations and contacts."
    homepage = "https://intercom.com"
    icon = "django_ai_sdk/integrations/intercom/icon.png"
    url = "https://mcp.intercom.com/mcp"
    auth = "oauth"
    default_tools = []
