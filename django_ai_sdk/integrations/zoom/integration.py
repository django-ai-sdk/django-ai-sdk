from __future__ import annotations

from django_ai_sdk.integrations.mcp.loader import MCPIntegration


class ZoomIntegration(MCPIntegration):
    name = "zoom"
    label = "Zoom"
    category = "productivity"
    description = "Schedule Zoom meetings and read meeting recordings and summaries."
    homepage = "https://zoom.us"
    simple_icon = "zoom"
    url = "https://mcp.zoom.us/mcp/zoom/streamable"
    auth = "oauth"
    supports_client_registration = False
    default_tools = []
