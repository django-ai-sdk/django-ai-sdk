from __future__ import annotations

from django.apps import apps

from django_ai_sdk.utils import resolve_setting

SKILLS_APP = "django_ai_sdk.skills"


def is_installed() -> bool:
    return apps.is_installed(SKILLS_APP)


def get_skill_registry() -> dict[str, str]:
    """AI_SDK_SKILLS: a key runtime agents pick by, to a dotted path of a skill, pack or store."""
    return dict(resolve_setting("AI_SDK_SKILLS", {}))


__all__ = ["SKILLS_APP", "get_skill_registry", "is_installed"]
