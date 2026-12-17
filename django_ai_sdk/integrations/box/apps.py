from __future__ import annotations

from django_ai_sdk.integrations.apps import IntegrationAppConfig


class BoxConfig(IntegrationAppConfig):
    default = True
    name = "django_ai_sdk.integrations.box"
    label = "django_ai_sdk_box"
    integration = "django_ai_sdk.integrations.box.integration.BoxIntegration"
