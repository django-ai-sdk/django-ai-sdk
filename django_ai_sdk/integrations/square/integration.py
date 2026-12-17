from __future__ import annotations

from django_ai_sdk.integrations.mcp.loader import MCPIntegration


class SquareIntegration(MCPIntegration):
    name = "square"
    label = "Square"
    category = "commerce"
    description = "Manage Square payments, orders, catalog and customers."
    homepage = "https://square.com"
    icon = "django_ai_sdk/integrations/square/icon.png"
    url = "https://mcp.squareup.com/mcp"
    auth = "oauth"
    default_tools = []
