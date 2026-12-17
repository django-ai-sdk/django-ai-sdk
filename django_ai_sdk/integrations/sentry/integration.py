from __future__ import annotations

from django_ai_sdk.integrations.mcp.loader import MCPIntegration


class SentryIntegration(MCPIntegration):
    name = "sentry"
    label = "Sentry"
    category = "development"
    description = "Look into Sentry errors, issues and traces."
    homepage = "https://sentry.io"
    icon = "django_ai_sdk/integrations/sentry/icon.png"
    url = "https://mcp.sentry.dev/mcp"
    auth = "oauth"
    default_tools = []
