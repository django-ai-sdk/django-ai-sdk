from __future__ import annotations

from django_ai_sdk.integrations.mcp.loader import MCPIntegration


class StackOverflowIntegration(MCPIntegration):
    name = "stack_overflow"
    label = "Stack Overflow"
    category = "development"
    description = "Search Stack Overflow questions and answers."
    homepage = "https://stackoverflow.com"
    simple_icon = "stackoverflow"
    url = "https://mcp.stackoverflow.com"
    auth = "oauth"
    default_tools = []
