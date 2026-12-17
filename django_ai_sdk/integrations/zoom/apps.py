from __future__ import annotations

from django_ai_sdk.integrations.apps import IntegrationAppConfig


class ZoomConfig(IntegrationAppConfig):
    default = True
    name = "django_ai_sdk.integrations.zoom"
    label = "django_ai_sdk_zoom"
    integration = "django_ai_sdk.integrations.zoom.integration.ZoomIntegration"
