from __future__ import annotations

from django_ai_sdk.integrations.apps import IntegrationAppConfig


class GoogleBigQueryConfig(IntegrationAppConfig):
    default = True
    name = "django_ai_sdk.integrations.google_bigquery"
    label = "django_ai_sdk_google_bigquery"
    integration = "django_ai_sdk.integrations.google_bigquery.integration.GoogleBigQueryIntegration"
