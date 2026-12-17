from __future__ import annotations

from django_ai_sdk.integrations.mcp.loader import MCPIntegration


class HubSpotIntegration(MCPIntegration):
    name = "hubspot"
    label = "HubSpot"
    category = "sales"
    description = "Read and update HubSpot contacts, companies and deals."
    homepage = "https://hubspot.com"
    simple_icon = "hubspot"
    url = "https://app.hubspot.com/mcp/v1/http"
    auth = "token"
    default_tools = []
