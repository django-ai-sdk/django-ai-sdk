from __future__ import annotations

from django_ai_sdk.integrations.mcp.loader import MCPIntegration


class CanvaIntegration(MCPIntegration):
    name = "canva"
    label = "Canva"
    category = "design"
    description = "Create, search and export Canva designs."
    homepage = "https://canva.com"
    icon = "django_ai_sdk/integrations/canva/icon.jpeg"
    url = "https://mcp.canva.com/mcp"
    auth = "oauth"
    default_tools = []
