from __future__ import annotations

from django_ai_sdk.integrations.mcp.loader import MCPIntegration


class FigmaIntegration(MCPIntegration):
    name = "figma"
    label = "Figma"
    category = "design"
    description = "Read Figma designs, components and variables to build from."
    homepage = "https://figma.com"
    icon = "django_ai_sdk/integrations/figma/icon.png"
    url = "https://mcp.figma.com/mcp"
    auth = "oauth"
    default_tools = []
