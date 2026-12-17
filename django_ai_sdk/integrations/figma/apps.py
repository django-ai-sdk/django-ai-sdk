from __future__ import annotations

from django_ai_sdk.integrations.apps import IntegrationAppConfig


class FigmaConfig(IntegrationAppConfig):
    default = True
    name = "django_ai_sdk.integrations.figma"
    label = "django_ai_sdk_figma"
    integration = "django_ai_sdk.integrations.figma.integration.FigmaIntegration"
