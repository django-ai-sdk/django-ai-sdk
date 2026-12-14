from __future__ import annotations

from typing import TYPE_CHECKING

from django.core.cache import cache

from django_ai_sdk.logger import get_logger
from django_ai_sdk.utils import resolve_setting

if TYPE_CHECKING:
    from datetime import datetime

    from django.contrib.auth.base_user import AbstractBaseUser
    from django.contrib.auth.models import AnonymousUser

    from django_ai_sdk.integrations.base import Integration
    from django_ai_sdk.integrations.mcp.models import MCPServerConfig
    from django_ai_sdk.integrations.models import IntegrationAccount
    from django_ai_sdk.integrations.openapi.models import OpenAPIIntegrationConfig

    type IntegrationRow = MCPServerConfig | IntegrationAccount | OpenAPIIntegrationConfig

logger = get_logger(__name__)

registered_integrations: dict[str, Integration] = {}

has_checked_orphans = False

warned_shadowed_names: set[str] = set()

mcp_cache: dict[str, tuple[datetime, Integration | None]] = {}

account_cache: dict[str, tuple[datetime, Integration | None]] = {}

openapi_cache: dict[str, tuple[datetime, Integration | None]] = {}

MCP_ROWS_CACHE_KEY = "django_ai_sdk:mcp_server_config:enabled_rows"

ACCOUNT_ROWS_CACHE_KEY = "django_ai_sdk:integration_account:enabled_rows"

OPENAPI_ROWS_CACHE_KEY = "django_ai_sdk:openapi_integration_config:enabled_rows"


def invalidate_db_rows_cache() -> None:
    cache.delete_many([MCP_ROWS_CACHE_KEY, ACCOUNT_ROWS_CACHE_KEY, OPENAPI_ROWS_CACHE_KEY])


def get_registered_integration(name: str) -> Integration | None:
    return registered_integrations.get(name)


def register(service: Integration) -> None:
    if not service.name:
        raise ValueError(f"{type(service).__name__} must set a non-empty `name` to register")
    existing = registered_integrations.get(service.name)
    if existing is not None and type(existing) is not type(service):
        logger.warning(
            "Integration %r is registered by both %s and %s -- only %s is reachable "
            "under that name, and which one depends on Django's app-loading order. "
            "Give one of them a different `name`.",
            service.name,
            type(existing).__name__,
            type(service).__name__,
            type(service).__name__,
        )
    registered_integrations[service.name] = service


def warn_orphaned_config() -> None:
    global has_checked_orphans
    if has_checked_orphans:
        return
    has_checked_orphans = True

    from django_ai_sdk.integrations.config import configured_names

    orphaned = configured_names() - set(registered_integrations)
    if orphaned:
        logger.warning(
            "AI_SDK_INTEGRATIONS configures %s, but no installed app registers them; "
            "add each integration's app to INSTALLED_APPS",
            ", ".join(sorted(repr(name) for name in orphaned)),
        )


async def get_db_integrations() -> dict[str, Integration]:
    from django.apps import apps as django_apps

    from django_ai_sdk.integrations.models import IntegrationAccount

    cached_rows = await cache.aget_many(
        [MCP_ROWS_CACHE_KEY, ACCOUNT_ROWS_CACHE_KEY, OPENAPI_ROWS_CACHE_KEY]
    )
    mcp_rows: dict[str, Integration] = {}
    if django_apps.is_installed("django_ai_sdk.integrations.mcp"):
        from django_ai_sdk.integrations.mcp.models import MCPServerConfig

        mcp_rows = await build_row_integrations(
            MCPServerConfig, cached_rows.get(MCP_ROWS_CACHE_KEY), MCP_ROWS_CACHE_KEY, mcp_cache
        )
    openapi_rows: dict[str, Integration] = {}
    if django_apps.is_installed("django_ai_sdk.integrations.openapi"):
        from django_ai_sdk.integrations.openapi.models import OpenAPIIntegrationConfig

        # The spec is already read into `tools` on save.
        openapi_rows = await build_row_integrations(
            OpenAPIIntegrationConfig,
            cached_rows.get(OPENAPI_ROWS_CACHE_KEY),
            OPENAPI_ROWS_CACHE_KEY,
            openapi_cache,
            defer=("spec",),
        )
    accounts = await build_row_integrations(
        IntegrationAccount,
        cached_rows.get(ACCOUNT_ROWS_CACHE_KEY),
        ACCOUNT_ROWS_CACHE_KEY,
        account_cache,
    )
    return {**accounts, **openapi_rows, **mcp_rows}


async def build_row_integrations(
    model: type[IntegrationRow],
    rows: list[IntegrationRow] | None,
    cache_key: str,
    built: dict[str, tuple[datetime, Integration | None]],
    *,
    defer: tuple[str, ...] = (),
) -> dict[str, Integration]:
    if rows is None:
        ttl = resolve_setting("AI_SDK_MCP_SERVER_LIST_CACHE_TTL", 30)
        try:
            rows = [row async for row in model.objects.filter(enabled=True).defer(*defer)]
        except Exception:
            logger.exception("Failed to load %s rows; skipping for this call", model.__name__)
            return {}
        await cache.aset(cache_key, rows, timeout=ttl)

    result: dict[str, Integration] = {}
    for row in rows:
        if row.name in registered_integrations:
            if row.name not in warned_shadowed_names:
                warned_shadowed_names.add(row.name)
                logger.warning(
                    "%s %r is enabled, but an installed app already registers an "
                    "integration under that name -- the installed app always wins, so "
                    "this row is never used. Rename the row.",
                    model.__name__,
                    row.name,
                )
            continue
        cached = built.get(row.name)
        if cached is None or cached[0] != row.updated_at:
            cached = (row.updated_at, row.to_integration())
            built[row.name] = cached
        if cached[1] is not None:
            result[row.name] = cached[1]
    return result


async def get_all_integrations() -> dict[str, Integration]:
    warn_orphaned_config()
    merged = dict(registered_integrations)
    merged.update(await get_db_integrations())
    return merged


async def get_owned_integrations(
    user: AbstractBaseUser | AnonymousUser | None,
) -> dict[str, Integration]:
    """The enabled database integrations that belong to user."""
    if user is None or not user.is_authenticated:
        return {}
    return {
        name: integration
        for name, integration in (await get_db_integrations()).items()
        if integration.is_owned_by(user)
    }


async def get_integrations(names: list[str]) -> dict[str, Integration]:
    """Unknown names are skipped."""
    warn_orphaned_config()
    merged = dict(registered_integrations)
    if set(names) - set(merged):
        merged.update(await get_db_integrations())
    return {name: merged[name] for name in names if name in merged}


def reset_registry() -> None:
    global has_checked_orphans
    registered_integrations.clear()
    mcp_cache.clear()
    account_cache.clear()
    openapi_cache.clear()
    warned_shadowed_names.clear()
    invalidate_db_rows_cache()
    has_checked_orphans = False
