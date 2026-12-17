from __future__ import annotations

from django_ai_sdk.integrations.apps import IntegrationAppConfig


class CanvaConfig(IntegrationAppConfig):
    default = True
    name = "django_ai_sdk.integrations.canva"
    label = "django_ai_sdk_canva"
    integration = "django_ai_sdk.integrations.canva.integration.CanvaIntegration"
