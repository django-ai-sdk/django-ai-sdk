from __future__ import annotations

from django.apps import AppConfig


class OpenAPIConfig(AppConfig):
    name = "django_ai_sdk.integrations.openapi"
    label = "django_ai_sdk_openapi"
    verbose_name = "Django AI SDK — OpenAPI integrations"

    def ready(self) -> None:
        from django.db.models.signals import post_delete, post_save

        from django_ai_sdk.integrations.models import invalidate_cached_rows
        from django_ai_sdk.integrations.openapi.models import OpenAPIIntegrationConfig

        post_save.connect(
            invalidate_cached_rows,
            sender=OpenAPIIntegrationConfig,
            dispatch_uid="openapi_integration_config_saved",
        )
        post_delete.connect(
            invalidate_cached_rows,
            sender=OpenAPIIntegrationConfig,
            dispatch_uid="openapi_integration_config_deleted",
        )
