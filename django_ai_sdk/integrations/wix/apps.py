from __future__ import annotations

from django_ai_sdk.integrations.apps import IntegrationAppConfig


class WixConfig(IntegrationAppConfig):
    default = True
    name = "django_ai_sdk.integrations.wix"
    label = "django_ai_sdk_wix"
    integration = "django_ai_sdk.integrations.wix.integration.WixIntegration"
