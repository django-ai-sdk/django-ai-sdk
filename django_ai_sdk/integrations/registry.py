from __future__ import annotations

from typing import TYPE_CHECKING, Any

from django.core.cache import cache
from django.db.models.signals import post_delete, post_save

from django_ai_sdk.logger import get_logger
from django_ai_sdk.utils import resolve_setting

if TYPE_CHECKING:
    from datetime import datetime

    from django.db.models import Model

    from django_ai_sdk.integrations.base import Integration

logger = get_logger(__name__)

_registry: dict[str, Integration] = {}

_checked_orphans = False

_warned_shadowed: set[str] = set()

_db_cache: dict[str, tuple[datetime, Integration]] = {}

_ROWS_CACHE_KEY = "django_ai_sdk:mcp_server_config:enabled_rows"


def invalidate_db_rows_cache() -> None:
    cache.delete(_ROWS_CACHE_KEY)


def register(service: Integration) -> None:
    if not service.name:
        raise ValueError(f"{type(service).__name__} must set a non-empty `name` to register")
    existing = _registry.get(service.name)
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
    _registry[service.name] = service


def _warn_orphaned_config() -> None:
    global _checked_orphans
    if _checked_orphans:
        return
    _checked_orphans = True

    from django_ai_sdk.integrations.config import configured_names

    orphaned = configured_names() - set(_registry)
    if orphaned:
        logger.warning(
            "AI_SDK_INTEGRATIONS configures %s, but no installed app registers them; "
            "add each integration's app to INSTALLED_APPS",
            ", ".join(sorted(repr(name) for name in orphaned)),
        )


# Models whose enabled rows are integrations, with fields the registry doesn't
# need. Each row has a unique `name`, `enabled`, `updated_at` and `to_integration()`.
_db_sources: list[tuple[type[Model], tuple[str, ...]]] = []


def register_db_source(model: type[Model], *, defer: tuple[str, ...] = ()) -> None:
    """Make model's enabled rows integrations; call from AppConfig.ready()."""
    if any(source is model for source, _ in _db_sources):
        return
    _db_sources.append((model, defer))
    post_save.connect(
        _invalidate, sender=model, dispatch_uid=f"ai_sdk_db_source_save_{model._meta.label}"
    )
    post_delete.connect(
        _invalidate, sender=model, dispatch_uid=f"ai_sdk_db_source_delete_{model._meta.label}"
    )


def _invalidate(**kwargs: object) -> None:
    invalidate_db_rows_cache()


async def _db_rows() -> list[Any]:
    rows: list[Any] = []
    for model, defer in _db_sources:
        try:
            rows.extend([row async for row in model.objects.filter(enabled=True).defer(*defer)])
        except Exception:
            logger.exception(
                "Failed to load DB-declared %s rows; skipping for this call", model.__name__
            )
    return rows


async def _db_integrations() -> dict[str, Integration]:
    ttl = resolve_setting("AI_SDK_MCP_SERVER_LIST_CACHE_TTL", 30)
    rows = await cache.aget(_ROWS_CACHE_KEY)
    if rows is None:
        rows = await _db_rows()
        await cache.aset(_ROWS_CACHE_KEY, rows, timeout=ttl)

    result: dict[str, Integration] = {}
    for row in rows:
        key = f"{type(row).__name__}:{row.name}"
        if row.name in _registry or row.name in result:
            if key not in _warned_shadowed:
                _warned_shadowed.add(key)
                logger.warning(
                    "%s %r is enabled, but %s already registers an integration under that "
                    "name, so this row is never used. Rename one of them.",
                    type(row).__name__,
                    row.name,
                    "an installed app" if row.name in _registry else "an earlier database row",
                )
            continue
        cached = _db_cache.get(key)
        if cached is not None and cached[0] == row.updated_at:
            result[row.name] = cached[1]
            continue
        integration = row.to_integration()
        _db_cache[key] = (row.updated_at, integration)
        result[row.name] = integration
    return result


async def get_all_integrations() -> dict[str, Integration]:
    _warn_orphaned_config()
    merged = dict(_registry)
    merged.update(await _db_integrations())
    return merged


async def get_integrations(names: list[str]) -> dict[str, Integration]:
    """Unknown names are skipped."""
    _warn_orphaned_config()
    merged = dict(_registry)
    if set(names) - set(merged):
        merged.update(await _db_integrations())
    return {name: merged[name] for name in names if name in merged}


def reset_registry() -> None:
    global _checked_orphans
    _registry.clear()
    _db_cache.clear()
    _warned_shadowed.clear()
    invalidate_db_rows_cache()
    _checked_orphans = False
