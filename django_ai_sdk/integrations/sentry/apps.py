from __future__ import annotations

from django_ai_sdk.integrations.apps import IntegrationAppConfig


class SentryConfig(IntegrationAppConfig):
    default = True
    name = "django_ai_sdk.integrations.sentry"
    label = "django_ai_sdk_sentry"
    integration = "django_ai_sdk.integrations.sentry.integration.SentryIntegration"
