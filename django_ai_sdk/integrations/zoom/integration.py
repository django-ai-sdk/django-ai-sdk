from __future__ import annotations

from django_ai_sdk.integrations.mcp.loader import MCPIntegration


class ZoomIntegration(MCPIntegration):
    name = "zoom"
    label = "Zoom"
    category = "productivity"
    description = "Schedule Zoom meetings and read meeting recordings and summaries."
    homepage = "https://zoom.us"
    icon = "django_ai_sdk/integrations/zoom/icon.png"
    url = "https://mcp.zoom.us/mcp/zoom/streamable"
    auth = "oauth"
    default_tools = []
