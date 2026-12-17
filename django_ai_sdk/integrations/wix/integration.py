from __future__ import annotations

from django_ai_sdk.integrations.mcp.loader import MCPIntegration


class WixIntegration(MCPIntegration):
    name = "wix"
    label = "Wix"
    category = "design"
    description = "Build and manage Wix sites, content and stores."
    homepage = "https://wix.com"
    icon = "django_ai_sdk/integrations/wix/icon.png"
    url = "https://mcp.wix.com/mcp"
    auth = "oauth"
    default_tools = []
