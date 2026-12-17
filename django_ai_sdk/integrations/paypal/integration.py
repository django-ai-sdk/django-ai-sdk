from __future__ import annotations

from django_ai_sdk.integrations.mcp.loader import MCPIntegration


class PayPalIntegration(MCPIntegration):
    name = "paypal"
    label = "PayPal"
    category = "commerce"
    description = "Create invoices, orders and payment links with PayPal."
    homepage = "https://paypal.com"
    icon = "django_ai_sdk/integrations/paypal/icon.png"
    url = "https://mcp.paypal.com/mcp"
    auth = "oauth"
    default_tools = []
