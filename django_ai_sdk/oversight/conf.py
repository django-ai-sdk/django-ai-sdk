from __future__ import annotations

from typing import Any

from django.apps import apps
from django.conf import settings
from django.core.exceptions import ImproperlyConfigured
from django.utils.module_loading import import_string

from django_ai_sdk.oversight.types import Capture

APP_LABEL = "django_ai_sdk_oversight"

STREAM_MODES = ("auto", "live")
FAIL_MODES = ("closed", "open")
RETENTION_KINDS = ("content", "metadata")
SCHEDULED_JOBS = ("prune", "sweep")

DEFAULTS: dict[str, Any] = {
    "ENABLED": True,
    "DEFAULT_POLICY": "",
    "CAPTURE": Capture.MASKED,
    "STREAM_MODE": "auto",
    "JUDGES": {},
    "DEADLINE_MS": {"gate": 1000, "tool": 1000, "finish": 2_000},
    "MAX_INPUT_CHARS": 100_000,
    "MAX_OTHER_TEXT_CHUNKS": 10,
    "CLIENT_DETAIL": "actions",
    "FAIL_MODE": "closed",
    "RETENTION": {"content": 90, "metadata": 730},
    "NOTIFIERS": [],
    "RUNTIME_CACHE_SECONDS": 10,
    "UNGUARDED_MODEL_CALLS": "refuse",
    "SCHEDULE": {},
}

UNGUARDED_MODES = ("refuse", "warn", "allow")


def configured(name: str = "AI_SDK_OVERSIGHT") -> Any:
    return getattr(settings, name, None) or {}


def setting_from(name: str, defaults: dict[str, Any], key: str) -> Any:
    user_settings = configured(name)
    if not isinstance(user_settings, dict):
        raise ImproperlyConfigured(f"{name} must be a dict, not a {type(user_settings).__name__}.")
    default = defaults[key]
    value = user_settings.get(key, default)
    if isinstance(value, dict) and isinstance(default, dict):
        return {**default, **value}
    return value


def setting(key: str) -> Any:
    return setting_from("AI_SDK_OVERSIGHT", DEFAULTS, key)


def validate_choice(key: str, value: Any, choices: tuple[str, ...]) -> str:
    if value not in choices:
        raise ValueError(f"{key} {value!r} is not one of {list(choices)}")
    return str(value)


def default_stream_mode() -> str:
    try:
        return validate_choice("stream_mode", setting("STREAM_MODE"), STREAM_MODES)
    except ValueError as exc:
        raise ImproperlyConfigured(f'AI_SDK_OVERSIGHT["STREAM_MODE"]: {exc}') from None


def default_fail_mode() -> str:
    return "open" if setting("FAIL_MODE") == "open" else "closed"


def build_configured[T](spec: dict[str, Any], base: type[T], package: str) -> T:
    """Build `base` from `{"class": name in package or dotted path, **kwargs}`."""
    if not isinstance(spec, dict):
        raise ImproperlyConfigured(f'{spec!r} is not a {{"class": ..., **kwargs}} config')
    config = dict(spec)
    path = config.pop("class", "")
    if not path:
        raise ImproperlyConfigured(f"{base.__name__} config {config!r} has no 'class'")
    if isinstance(path, str) and "." not in path:
        path = f"{package}.{path}"
    cls = import_string(path) if isinstance(path, str) else path
    if not (isinstance(cls, type) and issubclass(cls, base)):
        raise ImproperlyConfigured(f"{path!r} is not a {base.__name__} subclass")
    return cls(**config)


def is_retention(value: Any) -> bool:
    return isinstance(value, dict) and all(
        kind in RETENTION_KINDS and type(days) is int and days >= 1 for kind, days in value.items()
    )


def validate_retention(value: Any) -> dict[str, int]:
    if not is_retention(value):
        raise ValueError(
            f"retention must map 'content' and/or 'metadata' to whole days of at least 1, not {value!r}"
        )
    return dict(value)


def is_cron(value: Any) -> bool:
    if not isinstance(value, str) or len(value.split()) != 5:
        return False
    try:
        from croniter import croniter
    except ImportError:  # croniter comes with the dbos extra, which runs the schedule
        return True
    return bool(croniter.is_valid(value))


def is_schedule(value: Any) -> bool:
    return isinstance(value, dict) and all(
        job in SCHEDULED_JOBS and is_cron(cron) for job, cron in value.items()
    )


def is_durable_installed() -> bool:
    return apps.is_installed("django_ai_sdk.durable")


def dbos_schedule() -> dict[str, str]:
    """The cron of each job DBOS runs; empty without `django_ai_sdk.durable` or a valid
    SCHEDULE (an invalid one is ai_sdk.oversight.E012).
    """
    schedule = setting("SCHEDULE")
    return dict(schedule) if is_durable_installed() and is_schedule(schedule) else {}


def deadline_ms(stage: str) -> float | None:
    return (setting("DEADLINE_MS") or {}).get(str(stage))


def is_installed() -> bool:
    return apps.is_installed("django_ai_sdk.oversight")


def is_enabled() -> bool:
    return is_installed() and bool(setting("ENABLED"))
