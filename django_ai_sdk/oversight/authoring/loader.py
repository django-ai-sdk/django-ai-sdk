from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from asgiref.sync import sync_to_async

from django_ai_sdk.logger import get_logger
from django_ai_sdk.oversight.authoring.definitions import (
    DefinitionError,
    check_definition,
    is_authored,
)
from django_ai_sdk.oversight.registry import find_policy_class, register_policy, unregister_policy

if TYPE_CHECKING:
    from datetime import datetime

    from django_ai_sdk.oversight.authoring.models import AuthoredPolicy

logger = get_logger(__name__)


@dataclass
class LoadedPolicies:
    """What one process has registered from the stored rows."""

    stamp: dict[str, datetime] | None = None
    loaded: dict[str, datetime] = field(default_factory=dict)
    broken: dict[str, str] = field(default_factory=dict)


loaded_policies = LoadedPolicies()


async def aload_authored_policies(seen: LoadedPolicies = loaded_policies) -> None:
    await sync_to_async(load_authored_policies)(seen)


def load_authored_policies(seen: LoadedPolicies = loaded_policies) -> None:
    """Register every stored row that changed since `seen`; unregister the deleted ones."""
    from django_ai_sdk.oversight.authoring.models import AuthoredPolicy

    stamp = dict(AuthoredPolicy.objects.values_list("name", "updated_at"))
    if stamp == seen.stamp:
        return
    for name in [loaded for loaded in seen.loaded if loaded not in stamp]:
        _unregister(seen, name)
    for row in AuthoredPolicy.objects.all():
        _register(seen, row)
    seen.stamp = stamp


def _register(seen: LoadedPolicies, row: AuthoredPolicy) -> None:
    name = row.name
    definition = row.get_definition()
    if not row.is_active:
        definition |= {"lenses": [], "rules": []}
    try:
        cls, _ = check_definition(name, definition)
    except DefinitionError as exc:
        seen.broken[name] = str(exc)
        logger.error("Authored policy {!r} does not load: {}", name, exc)
        _unregister(seen, name, keep_broken=True)
        return
    if is_authored(find_policy_class(name)):
        unregister_policy(name)
    register_policy(cls)
    seen.loaded[name] = row.updated_at
    seen.broken.pop(name, None)


def _unregister(seen: LoadedPolicies, name: str, *, keep_broken: bool = False) -> None:
    if is_authored(find_policy_class(name)):
        unregister_policy(name)
    seen.loaded.pop(name, None)
    if not keep_broken:
        seen.broken.pop(name, None)
