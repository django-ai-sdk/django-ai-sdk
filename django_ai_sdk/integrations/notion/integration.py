from __future__ import annotations

from django_ai_sdk.integrations.mcp.loader import MCPIntegration


class NotionIntegration(MCPIntegration):
    name = "notion"
    label = "Notion"
    category = "productivity"
    description = "Search, read and edit Notion pages and databases."
    homepage = "https://notion.so"
    simple_icon = "notion"
    url = "https://mcp.notion.com/mcp"
    auth = "oauth"
    default_tools = ["notion-search"]
