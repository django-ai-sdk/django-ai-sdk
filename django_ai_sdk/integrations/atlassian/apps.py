from __future__ import annotations

from django_ai_sdk.integrations.apps import IntegrationAppConfig


class AtlassianConfig(IntegrationAppConfig):
    default = True
    name = "django_ai_sdk.integrations.atlassian"
    label = "django_ai_sdk_atlassian"
    integration = "django_ai_sdk.integrations.atlassian.integration.AtlassianIntegration"
