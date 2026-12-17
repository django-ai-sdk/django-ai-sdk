from __future__ import annotations

from django_ai_sdk.integrations.mcp.loader import MCPIntegration


class FigmaIntegration(MCPIntegration):
    name = "figma"
    label = "Figma"
    category = "design"
    description = "Read Figma designs, components and variables to build from."
    homepage = "https://figma.com"
    simple_icon = "figma"
    url = "https://mcp.figma.com/mcp"
    auth = "oauth"
    supports_client_registration = False
    default_tools = []
