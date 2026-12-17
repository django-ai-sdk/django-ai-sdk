from __future__ import annotations

from django_ai_sdk.integrations.mcp.loader import MCPIntegration


class StripeIntegration(MCPIntegration):
    name = "stripe"
    label = "Stripe"
    category = "commerce"
    description = "Manage Stripe customers, payments, invoices and subscriptions."
    homepage = "https://stripe.com"
    simple_icon = "stripe"
    url = "https://mcp.stripe.com/"
    auth = "oauth"
    default_tools = []
