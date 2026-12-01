from __future__ import annotations

from typing import TYPE_CHECKING, Any

from django.apps import AppConfig
from django.core.checks import Error, Warning
from django.core.checks import register as register_check
from django.core.exceptions import ImproperlyConfigured

from django_ai_sdk.checks import dict_setting_errors
from django_ai_sdk.oversight.conf import configured, setting_from

if TYPE_CHECKING:
    from collections.abc import Callable

PREFIX = "ai_sdk.oversight.authoring"
SETTING = "AI_SDK_OVERSIGHT_AUTHORING"

AUTHORING_DEFAULTS: dict[str, Any] = {
    "MUST_EXTEND": [],
}


def _is_name_list(value: Any) -> bool:
    return isinstance(value, list | tuple) and all(isinstance(name, str) for name in value)


ACCEPTS: dict[str, tuple[Callable[[Any], bool], str]] = {
    "MUST_EXTEND": (_is_name_list, "a list of policy names, such as ['security']")
}


def authoring_setting(key: str) -> Any:
    return setting_from(SETTING, AUTHORING_DEFAULTS, key)


class AuthoringConfig(AppConfig):
    default_auto_field = "django.db.models.BigAutoField"
    name = "django_ai_sdk.oversight.authoring"
    label = "django_ai_sdk_oversight_authoring"
    verbose_name = "Oversight authoring"

    def ready(self) -> None:
        from django.apps import apps

        from django_ai_sdk.oversight.apps import extend
        from django_ai_sdk.permissions import Operation

        if not apps.is_installed("django_ai_sdk.oversight"):
            raise ImproperlyConfigured(
                f"{self.name} needs django_ai_sdk.oversight in INSTALLED_APPS"
            )
        extend(
            permissions={
                Operation.VIEW_OVERSIGHT_AUTHORING: f"{self.label}.view_authoredpolicy",
                Operation.AUTHOR_OVERSIGHT: f"{self.label}.change_authoredpolicy",
            },
            routes="django_ai_sdk.contrib.ninja.oversight_authoring",
        )
        from django_ai_sdk.oversight.authoring.loader import aload_authored_policies
        from django_ai_sdk.oversight.registry import register_policy_loader

        register_check(check_authoring)
        register_check(check_authoring_deploy, deploy=True)
        register_policy_loader(aload_authored_policies)


def check_authoring(app_configs: Any = None, **kwargs: Any) -> list[Any]:
    from django_ai_sdk.oversight.authoring.definitions import is_authored
    from django_ai_sdk.oversight.registry import find_policy_class

    found = dict_setting_errors(SETTING, ACCEPTS, PREFIX)
    if found:
        return found
    for name in authoring_setting("MUST_EXTEND"):
        cls = find_policy_class(name)
        if cls is None or is_authored(cls):
            found.append(
                Error(
                    f'AI_SDK_OVERSIGHT_AUTHORING["MUST_EXTEND"] names {name!r}, which no code registers.',
                    hint="Name a pack or a policy declared in code, such as 'security'.",
                    id=f"{PREFIX}.E001",
                )
            )
    return found


def check_authoring_deploy(app_configs: Any = None, **kwargs: Any) -> list[Any]:
    if not isinstance(configured(SETTING), dict) or authoring_setting("MUST_EXTEND"):
        return []
    return [
        Warning(
            "Authored policies need not extend any policy: an operator can define one "
            "without the protective rules code declares, for every agent that names it.",
            hint='Set AI_SDK_OVERSIGHT_AUTHORING["MUST_EXTEND"], such as ["security"].',
            id=f"{PREFIX}.W001",
        )
    ]
