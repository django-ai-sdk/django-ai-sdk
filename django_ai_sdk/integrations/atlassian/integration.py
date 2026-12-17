from __future__ import annotations

from django_ai_sdk.integrations.mcp.loader import MCPIntegration


class AtlassianIntegration(MCPIntegration):
    name = "atlassian"
    label = "Atlassian"
    category = "productivity"
    description = "Search and update Jira issues and Confluence pages."
    homepage = "https://atlassian.com"
    icon = "django_ai_sdk/integrations/atlassian/icon.png"
    url = "https://mcp.atlassian.com/v1/mcp"
    auth = "oauth"
    default_tools = []
