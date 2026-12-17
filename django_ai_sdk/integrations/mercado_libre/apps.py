from __future__ import annotations

from django_ai_sdk.integrations.apps import IntegrationAppConfig


class MercadoLibreConfig(IntegrationAppConfig):
    default = True
    name = "django_ai_sdk.integrations.mercado_libre"
    label = "django_ai_sdk_mercado_libre"
    integration = "django_ai_sdk.integrations.mercado_libre.integration.MercadoLibreIntegration"
