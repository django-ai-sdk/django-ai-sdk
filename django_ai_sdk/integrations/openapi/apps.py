from __future__ import annotations

from django.apps import AppConfig


class OpenAPIConfig(AppConfig):
    name = "django_ai_sdk.integrations.openapi"
    label = "django_ai_sdk_openapi"
    verbose_name = "Django AI SDK — OpenAPI integrations"

    def ready(self) -> None:
        from django_ai_sdk.integrations.openapi.models import OpenAPIIntegrationConfig
        from django_ai_sdk.integrations.registry import register_db_source

        register_db_source(OpenAPIIntegrationConfig, defer=("spec",))
