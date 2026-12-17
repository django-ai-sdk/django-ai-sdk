from __future__ import annotations

from django_ai_sdk.integrations.apps import IntegrationAppConfig


class CloudflareDocsConfig(IntegrationAppConfig):
    default = True
    name = "django_ai_sdk.integrations.cloudflare_docs"
    label = "django_ai_sdk_cloudflare_docs"
    integration = "django_ai_sdk.integrations.cloudflare_docs.integration.CloudflareDocsIntegration"
