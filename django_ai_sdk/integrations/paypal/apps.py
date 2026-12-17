from __future__ import annotations

from django_ai_sdk.integrations.apps import IntegrationAppConfig


class PayPalConfig(IntegrationAppConfig):
    default = True
    name = "django_ai_sdk.integrations.paypal"
    label = "django_ai_sdk_paypal"
    integration = "django_ai_sdk.integrations.paypal.integration.PayPalIntegration"
