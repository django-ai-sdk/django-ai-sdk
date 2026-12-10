from __future__ import annotations

from typing import TYPE_CHECKING, Any

from django.core.checks import Error, Warning  # noqa: A004

from django_ai_sdk.skills import conf as skills_conf
from django_ai_sdk.skills.conf import SKILLS_APP

if TYPE_CHECKING:
    from collections.abc import Callable

PREFIX = "ai_sdk"
OVERSIGHT_APP = "django_ai_sdk.oversight"


def check_oversight_installed(app_configs: Any = None, **kwargs: Any) -> list[Any]:
    from django.apps import apps
    from django.conf import settings

    if apps.is_installed(OVERSIGHT_APP):
        return []
    messages: list[Any] = []
    hint = f"Add {OVERSIGHT_APP!r} to INSTALLED_APPS, or remove the policy."
    configured = getattr(settings, "AI_SDK_OVERSIGHT", None)
    default = configured.get("DEFAULT_POLICY") if isinstance(configured, dict) else None
    if default:
        messages.append(
            Error(
                f"AI_SDK_OVERSIGHT['DEFAULT_POLICY'] is {default!r}, but {OVERSIGHT_APP} is "
                "not installed: no turn is checked.",
                hint=hint,
                id=f"{PREFIX}.E001",
            )
        )
    from django_ai_sdk.agents.registry import registered_agent_classes

    for cls in registered_agent_classes():
        if _asks_for_policy(cls):
            messages.append(
                Error(
                    f"Agent {cls.__qualname__} asks for an oversight policy, but "
                    f"{OVERSIGHT_APP} is not installed: its turns run unguarded.",
                    hint=hint,
                    id=f"{PREFIX}.E001",
                )
            )
    return messages


def check_skills_installed(app_configs: Any = None, **kwargs: Any) -> list[Any]:
    if skills_conf.is_installed():
        return []
    from django_ai_sdk.agents.registry import registered_agent_classes

    skill_owners = [
        f"Agent {cls.__qualname__}"
        for cls in registered_agent_classes()
        if getattr(cls, "skills", None)
    ]
    if skills_conf.get_skill_registry():
        skill_owners.append("AI_SDK_SKILLS")
    return [
        Error(
            f"{owner} has skills, but {SKILLS_APP} is not installed.",
            hint=f"Add {SKILLS_APP!r} to INSTALLED_APPS.",
            id=f"{PREFIX}.E030",
        )
        for owner in skill_owners
    ]


_UNSHARED_CACHES = (
    "django.core.cache.backends.locmem.LocMemCache",
    "django.core.cache.backends.dummy.DummyCache",
)


def check_webhook_dedup_cache(app_configs: Any = None, **kwargs: Any) -> list[Any]:
    from django.conf import settings

    from django_ai_sdk.integrations.registry import registered_integrations
    from django_ai_sdk.integrations.webhooks.base import WebhookIntegration

    configured = getattr(settings, "AI_SDK_INTEGRATIONS", None) or {}
    webhooks = sorted(
        name
        for name, integration in registered_integrations.items()
        if isinstance(integration, WebhookIntegration) and name in configured
    )
    backend = settings.CACHES.get("default", {}).get("BACKEND", "")
    if not webhooks or backend not in _UNSHARED_CACHES:
        return []
    return [
        Warning(
            f"Webhook integrations {', '.join(webhooks)} dedup events in the default cache, "
            f"which is {backend.rsplit('.', 1)[-1]}: not shared between processes, so a "
            "redelivered or replayed event can be answered twice.",
            hint="Use a shared cache (Redis, Memcached or DatabaseCache) as CACHES['default'].",
            id=f"{PREFIX}.W001",
        )
    ]


def can_lock_files() -> bool:
    """durastream needs flock to tell a stream's writer from its readers in other processes."""
    try:
        import fcntl  # noqa: F401
    except ImportError:
        return False
    return True


def check_durable_streams(app_configs: Any = None, **kwargs: Any) -> list[Any]:
    from importlib.util import find_spec

    from django.apps import apps
    from django.conf import settings

    if not getattr(settings, "AI_SDK_DURABLE_STREAMS", False):
        return []
    errors = []
    if find_spec("durastream") is None:
        errors.append(
            Error(
                "AI_SDK_DURABLE_STREAMS is on, but durastream is not installed.",
                hint="Install django-ai-sdk[durable-streams].",
                id=f"{PREFIX}.E020",
            )
        )
    if not getattr(settings, "AI_SDK_DURABLE_STREAMS_PATH", ""):
        errors.append(
            Error(
                "AI_SDK_DURABLE_STREAMS is on, but AI_SDK_DURABLE_STREAMS_PATH is not set.",
                hint="Set a folder the web processes and the worker share.",
                id=f"{PREFIX}.E021",
            )
        )
    if not apps.is_installed("django_ai_sdk.durable"):
        errors.append(
            Error(
                "AI_SDK_DURABLE_STREAMS is on, but django_ai_sdk.durable is not installed: "
                "no worker runs the turns.",
                hint="Add 'django_ai_sdk.durable' to INSTALLED_APPS and run ai_sdk_worker.",
                id=f"{PREFIX}.E022",
            )
        )
    if not can_lock_files():
        errors.append(
            Error(
                "AI_SDK_DURABLE_STREAMS is on, but this platform has no flock (Windows): "
                "a request following a turn never sees the worker's events and hangs.",
                hint="Run the web server and the worker on Linux or macOS, or turn the setting off.",
                id=f"{PREFIX}.E023",
            )
        )
    return errors


def dict_setting_errors(
    name: str, accepts: dict[str, tuple[Callable[[Any], bool], str]], prefix: str
) -> list[Error]:
    from django.conf import settings

    user_settings = getattr(settings, name, None) or {}
    if not isinstance(user_settings, dict):
        return [
            Error(
                f"{name} must be a dict, not a {type(user_settings).__name__}.",
                hint="Set a dict, or remove it.",
                id=f"{prefix}.E012",
            )
        ]
    errors = []
    for key, value in user_settings.items():
        if key not in accepts:
            errors.append(
                Error(
                    f"{name} has an unknown key {key!r}.",
                    hint=f"The keys are {', '.join(accepts)}.",
                    id=f"{prefix}.E012",
                )
            )
        elif not accepts[key][0](value):
            errors.append(Error(f"{name}[{key!r}] must be {accepts[key][1]}.", id=f"{prefix}.E012"))
    return errors


def _asks_for_policy(cls: type) -> bool:
    from django_ai_sdk.agents.base import Agent

    if getattr(cls, "oversight", None) not in (None, False):
        return True
    return getattr(cls, "get_oversight", None) is not Agent.get_oversight


__all__ = [
    "check_durable_streams",
    "check_oversight_installed",
    "check_skills_installed",
    "check_webhook_dedup_cache",
    "dict_setting_errors",
]
