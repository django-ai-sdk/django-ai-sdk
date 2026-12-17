from __future__ import annotations

from django_ai_sdk.integrations.apps import IntegrationAppConfig


class StripeConfig(IntegrationAppConfig):
    default = True
    name = "django_ai_sdk.integrations.stripe"
    label = "django_ai_sdk_stripe"
    integration = "django_ai_sdk.integrations.stripe.integration.StripeIntegration"
