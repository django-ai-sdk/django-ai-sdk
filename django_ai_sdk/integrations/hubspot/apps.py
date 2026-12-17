from __future__ import annotations

from django_ai_sdk.integrations.apps import IntegrationAppConfig


class HubSpotConfig(IntegrationAppConfig):
    default = True
    name = "django_ai_sdk.integrations.hubspot"
    label = "django_ai_sdk_hubspot"
    integration = "django_ai_sdk.integrations.hubspot.integration.HubSpotIntegration"
