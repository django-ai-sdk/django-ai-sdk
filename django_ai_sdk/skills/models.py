from __future__ import annotations

from typing import Any

from django.conf import settings
from django.core.exceptions import ValidationError
from django.db import models

from django_ai_sdk.skills.definitions import (
    MAX_DESCRIPTION_LENGTH,
    MAX_NAME_LENGTH,
    Skill,
    check_skill_files,
)


class AgentSkills(models.Model):
    """The skill keys a runtime agent picks: AI_SDK_SKILLS keys or stored skill names."""

    agent = models.OneToOneField(
        "django_ai_sdk.AgentSettings", on_delete=models.CASCADE, related_name="agent_skills"
    )
    skill_keys = models.JSONField(default=list, blank=True)

    class Meta:
        verbose_name = "agent skills"
        verbose_name_plural = "agent skills"

    def __str__(self) -> str:
        return f"Skills of {self.agent_id}"


class StoredSkill(models.Model):
    """A skill written in the app: everyone's without an owner, else only the owner's."""

    name = models.CharField(
        max_length=MAX_NAME_LENGTH, help_text="Lowercase letters, digits and dashes."
    )
    description = models.TextField(max_length=MAX_DESCRIPTION_LENGTH, help_text="When to use it.")
    instructions = models.TextField(blank=True)
    files = models.JSONField(
        default=dict, blank=True, help_text="Files the skill reads once loaded: path to text."
    )
    owner = models.ForeignKey(
        str(settings.AUTH_USER_MODEL),
        null=True,
        blank=True,
        on_delete=models.CASCADE,
        related_name="stored_skills",
        help_text="Only this user has the skill; empty is everyone's.",
    )
    enabled = models.BooleanField(default=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    owner_id: Any

    class Meta:
        ordering = ["name"]
        constraints = [
            models.UniqueConstraint(
                fields=["name"],
                condition=models.Q(owner__isnull=True),
                name="stored_skill_shared_name",
            ),
            models.UniqueConstraint(fields=["owner", "name"], name="stored_skill_owned_name"),
        ]

    def __str__(self) -> str:
        return self.name

    def clean(self) -> None:
        super().clean()
        try:
            self.to_skill()
        except ValueError as exc:
            raise ValidationError(str(exc)) from exc

    def to_skill(self) -> Skill:
        check_skill_files(self.name, self.files)
        return Skill(
            name=self.name,
            description=self.description,
            instructions=self.instructions,
            files=self.files,
        )
