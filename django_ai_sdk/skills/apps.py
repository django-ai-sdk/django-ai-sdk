from __future__ import annotations

from django.apps import AppConfig


class SkillsConfig(AppConfig):
    default_auto_field = "django.db.models.BigAutoField"
    name = "django_ai_sdk.skills"
    label = "django_ai_sdk_skills"
    verbose_name = "Skills"
