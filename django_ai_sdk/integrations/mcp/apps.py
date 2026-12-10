from __future__ import annotations

from django.apps import AppConfig


class MCPConfig(AppConfig):
    name = "django_ai_sdk.integrations.mcp"
    label = "django_ai_sdk_mcp"
    verbose_name = "Django AI SDK — MCP toolkit"

    def ready(self) -> None:
        from django_ai_sdk.integrations.mcp.models import MCPServerConfig
        from django_ai_sdk.integrations.registry import register_db_source

        register_db_source(MCPServerConfig)
