from __future__ import annotations

from django_ai_sdk.integrations.apps import IntegrationAppConfig


class IntercomConfig(IntegrationAppConfig):
    default = True
    name = "django_ai_sdk.integrations.intercom"
    label = "django_ai_sdk_intercom"
    integration = "django_ai_sdk.integrations.intercom.integration.IntercomIntegration"
