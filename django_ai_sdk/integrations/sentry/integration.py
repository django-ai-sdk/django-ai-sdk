from __future__ import annotations

from django_ai_sdk.integrations.mcp.loader import MCPIntegration


class SentryIntegration(MCPIntegration):
    name = "sentry"
    label = "Sentry"
    category = "development"
    description = "Look into Sentry errors, issues and traces."
    homepage = "https://sentry.io"
    simple_icon = "sentry"
    url = "https://mcp.sentry.dev/mcp"
    auth = "oauth"
    default_tools = []
