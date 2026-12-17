from __future__ import annotations

from django.apps import AppConfig


class MCPConfig(AppConfig):
    name = "django_ai_sdk.integrations.mcp"
    label = "django_ai_sdk_mcp"
    verbose_name = "Django AI SDK — MCP toolkit"

    def ready(self) -> None:
        from django.db.models.signals import post_delete, post_save

        from django_ai_sdk.integrations.mcp.models import (
            MCPOAuthClient,
            MCPOAuthToken,
            MCPServerConfig,
        )
        from django_ai_sdk.integrations.registry import invalidate_db_rows_cache

        def _invalidate(**kwargs: object) -> None:
            invalidate_db_rows_cache()

        def _forget_credentials(instance: MCPServerConfig, **kwargs: object) -> None:
            MCPOAuthToken.objects.filter(server_name=instance.name).delete()
            MCPOAuthClient.objects.filter(server_name=instance.name).delete()

        # weak=False: nothing else holds this closure, so a weak receiver would be collected.
        post_save.connect(
            _invalidate,
            sender=MCPServerConfig,
            dispatch_uid="mcp_server_config_saved",
            weak=False,
        )
        post_delete.connect(
            _invalidate,
            sender=MCPServerConfig,
            dispatch_uid="mcp_server_config_deleted",
            weak=False,
        )
        post_delete.connect(
            _forget_credentials,
            sender=MCPServerConfig,
            dispatch_uid="mcp_server_config_credentials_deleted",
            weak=False,
        )
