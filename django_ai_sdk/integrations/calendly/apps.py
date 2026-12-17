from __future__ import annotations

from django_ai_sdk.integrations.apps import IntegrationAppConfig


class CalendlyConfig(IntegrationAppConfig):
    default = True
    name = "django_ai_sdk.integrations.calendly"
    label = "django_ai_sdk_calendly"
    integration = "django_ai_sdk.integrations.calendly.integration.CalendlyIntegration"
