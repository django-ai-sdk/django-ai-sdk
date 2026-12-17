from __future__ import annotations

from django_ai_sdk.integrations.mcp.loader import MCPIntegration


class StripeIntegration(MCPIntegration):
    name = "stripe"
    label = "Stripe"
    category = "commerce"
    description = "Manage Stripe customers, payments, invoices and subscriptions."
    homepage = "https://stripe.com"
    icon = "django_ai_sdk/integrations/stripe/icon.png"
    url = "https://mcp.stripe.com/"
    auth = "oauth"
    default_tools = []
