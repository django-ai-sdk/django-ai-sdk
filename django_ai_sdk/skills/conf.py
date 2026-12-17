from __future__ import annotations

from django.apps import apps

SKILLS_APP = "django_ai_sdk.skills"


def is_installed() -> bool:
    return apps.is_installed(SKILLS_APP)


__all__ = ["SKILLS_APP", "is_installed"]
