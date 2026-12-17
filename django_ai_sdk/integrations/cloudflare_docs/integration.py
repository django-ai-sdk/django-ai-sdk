from __future__ import annotations

from django_ai_sdk.integrations.mcp.loader import MCPIntegration


class CloudflareDocsIntegration(MCPIntegration):
    name = "cloudflare_docs"
    label = "Cloudflare Docs"
    category = "development"
    description = "Search Cloudflare's developer documentation."
    homepage = "https://cloudflare.com"
    icon = "django_ai_sdk/integrations/cloudflare_docs/icon.png"
    url = "https://docs.mcp.cloudflare.com/mcp"
    auth = "static"
    default_tools = []
