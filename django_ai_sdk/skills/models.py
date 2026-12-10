from __future__ import annotations

from django.db import models


class AgentSkills(models.Model):
    """The AI_SDK_SKILLS keys a runtime agent picks."""

    agent = models.OneToOneField(
        "django_ai_sdk.AgentSettings", on_delete=models.CASCADE, related_name="agent_skills"
    )
    skill_keys = models.JSONField(default=list, blank=True)

    class Meta:
        verbose_name = "agent skills"
        verbose_name_plural = "agent skills"

    def __str__(self) -> str:
        return f"Skills of {self.agent_id}"
