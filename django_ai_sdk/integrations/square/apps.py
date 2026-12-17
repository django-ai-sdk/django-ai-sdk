from __future__ import annotations

from django_ai_sdk.integrations.apps import IntegrationAppConfig


class SquareConfig(IntegrationAppConfig):
    default = True
    name = "django_ai_sdk.integrations.square"
    label = "django_ai_sdk_square"
    integration = "django_ai_sdk.integrations.square.integration.SquareIntegration"
