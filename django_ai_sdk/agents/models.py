from __future__ import annotations

import uuid
from typing import TYPE_CHECKING

from django.conf import settings
from django.db import models
from django.utils.text import slugify

from django_ai_sdk.managers import NaturalKeyManager

if TYPE_CHECKING:
    from collections.abc import Iterable

    from django.contrib.auth.base_user import AbstractBaseUser
    from django.contrib.auth.models import Group
    from django.db.models.base import ModelBase
    from django.db.models.fields.related_descriptors import RelatedManager


class AgentSettings(models.Model):
    id = models.UUIDField(default=uuid.uuid4, editable=False, primary_key=True, serialize=False)
    name = models.CharField(max_length=255)
    slug = models.SlugField(unique=True, max_length=100)
    model = models.CharField(max_length=255)
    system_prompt = models.TextField(blank=True, default="")
    agent = models.CharField(max_length=255, blank=True, default="")
    tools = models.JSONField(default=list, blank=True)
    memories = models.JSONField(default=list, blank=True)
    integrations = models.JSONField(default=list, blank=True)
    suggestion_enabled = models.BooleanField(default=False)
    title_generation = models.BooleanField(default=True)
    max_history = models.PositiveIntegerField(null=True, blank=True)
    compaction = models.BooleanField(
        null=True, blank=True, help_text="Compact long chats; empty follows AI_SDK_COMPACTION."
    )
    max_total_tokens = models.PositiveIntegerField(null=True, blank=True)
    remind_within_steps = models.PositiveSmallIntegerField(null=True, blank=True)
    backup_answer = models.BooleanField(default=False)
    file_upload = models.BooleanField(default=False)
    vision = models.BooleanField(default=False)
    required_tools = models.JSONField(default=list, blank=True)
    subagents = models.JSONField(default=list, blank=True)
    hidden = models.BooleanField(default=False)
    oversight_policy = models.CharField(
        max_length=100,
        blank=True,
        default="",
        help_text="The oversight policy this agent runs; empty uses DEFAULT_POLICY.",
    )
    active = models.BooleanField(default=True, db_index=True)
    is_public = models.BooleanField(default=False)
    position = models.PositiveSmallIntegerField(
        null=True, blank=True, help_text="Sort position in agent lists; empty sorts last."
    )

    agent_users: RelatedManager[AgentUser]
    agent_groups: RelatedManager[AgentGroup]

    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    objects = NaturalKeyManager("slug")

    class Meta:
        app_label = "django_ai_sdk"
        db_table = "django_ai_sdk_runtime_agents"
        ordering = [models.F("position").asc(nulls_last=True), "name"]
        verbose_name = "Agent Settings"
        verbose_name_plural = "Agent Settings"

    def __str__(self) -> str:
        return self.name

    @property
    def compaction_default(self) -> bool:
        from django_ai_sdk.utils import resolve_setting

        return bool(resolve_setting("AI_SDK_COMPACTION", False))

    @property
    def max_agent_steps(self) -> int:
        from django_ai_sdk.agents.config import get_runtime_agent_class

        return get_runtime_agent_class(self.agent).max_agent_steps

    def save(
        self,
        *,
        force_insert: bool | tuple[ModelBase, ...] = False,
        force_update: bool = False,
        using: str | None = None,
        update_fields: Iterable[str] | None = None,
    ) -> None:
        if not self.slug:
            self.slug = slugify(self.name)
        super().save(
            force_insert=force_insert,
            force_update=force_update,
            using=using,
            update_fields=update_fields,
        )

    def natural_key(self) -> tuple[str]:
        return (self.slug,)


class AgentUser(models.Model):
    agent = models.ForeignKey(
        AgentSettings,
        on_delete=models.CASCADE,
        related_name="agent_users",
    )
    user = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name="agents",
    )
    user_id: int
    can_manage = models.BooleanField(default=False)
    created_at = models.DateTimeField(auto_now_add=True)

    agent_id: int
    user_id: int

    objects = NaturalKeyManager("agent", "user")

    class Meta:
        app_label = "django_ai_sdk"
        db_table = "django_ai_sdk_runtime_agent_users"
        unique_together = [["agent", "user"]]

    def __str__(self) -> str:
        return f"{self.user} - {self.agent.name}"

    def natural_key(self) -> tuple[AgentSettings, AbstractBaseUser]:
        return (self.agent, self.user)


class AgentGroup(models.Model):
    agent = models.ForeignKey(
        AgentSettings,
        on_delete=models.CASCADE,
        related_name="agent_groups",
    )
    group = models.ForeignKey(
        "auth.Group",
        on_delete=models.CASCADE,
        related_name="agent_group_links",
    )
    can_manage = models.BooleanField(default=False)
    created_at = models.DateTimeField(auto_now_add=True)

    agent_id: int
    group_id: int

    objects = NaturalKeyManager("agent", "group")

    class Meta:
        app_label = "django_ai_sdk"
        db_table = "django_ai_sdk_runtime_agent_groups"
        unique_together = [["agent", "group"]]

    def __str__(self) -> str:
        return f"{self.group} - {self.agent.name}"

    def natural_key(self) -> tuple[AgentSettings, Group]:
        return (self.agent, self.group)
