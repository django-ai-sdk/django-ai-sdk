from __future__ import annotations

from django.apps import AppConfig


class OpenAPIConfig(AppConfig):
    name = "django_ai_sdk.integrations.openapi"
    label = "django_ai_sdk_openapi"
    verbose_name = "Django AI SDK — OpenAPI integrations"

    def ready(self) -> None:
        from django.db.models.signals import post_delete, post_save

        from django_ai_sdk.integrations.openapi.models import OpenAPIIntegrationConfig
        from django_ai_sdk.integrations.registry import invalidate_db_rows_cache

        def _invalidate(**kwargs: object) -> None:
            invalidate_db_rows_cache()

        # weak=False: nothing else holds this closure, so a weak receiver would be collected.
        post_save.connect(
            _invalidate,
            sender=OpenAPIIntegrationConfig,
            dispatch_uid="openapi_integration_config_saved",
            weak=False,
        )
        post_delete.connect(
            _invalidate,
            sender=OpenAPIIntegrationConfig,
            dispatch_uid="openapi_integration_config_deleted",
            weak=False,
        )
