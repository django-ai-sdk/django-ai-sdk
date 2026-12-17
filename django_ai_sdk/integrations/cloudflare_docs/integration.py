from __future__ import annotations

from django_ai_sdk.integrations.mcp.loader import MCPIntegration


class CloudflareDocsIntegration(MCPIntegration):
    name = "cloudflare_docs"
    label = "Cloudflare Docs"
    category = "development"
    description = "Search Cloudflare's developer documentation."
    homepage = "https://cloudflare.com"
    simple_icon = "cloudflare"
    url = "https://docs.mcp.cloudflare.com/mcp"
    auth = "static"
    default_tools = []
