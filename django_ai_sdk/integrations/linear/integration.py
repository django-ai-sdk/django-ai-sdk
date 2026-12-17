from __future__ import annotations

from django_ai_sdk.integrations.mcp.loader import MCPIntegration


class LinearIntegration(MCPIntegration):
    name = "linear"
    label = "Linear"
    category = "productivity"
    description = "Create, search and update Linear issues and projects."
    homepage = "https://linear.app"
    simple_icon = "linear"
    url = "https://mcp.linear.app/mcp"
    auth = "token"
    default_tools = ["list_issues"]
