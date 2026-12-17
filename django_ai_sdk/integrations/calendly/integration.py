from __future__ import annotations

from django_ai_sdk.integrations.mcp.loader import MCPIntegration


class CalendlyIntegration(MCPIntegration):
    name = "calendly"
    label = "Calendly"
    category = "productivity"
    description = "Check availability and manage Calendly event types and bookings."
    homepage = "https://calendly.com"
    icon = "django_ai_sdk/integrations/calendly/icon.jpeg"
    url = "https://mcp.calendly.com"
    auth = "oauth"
    default_tools = []
