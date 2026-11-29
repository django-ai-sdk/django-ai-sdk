from __future__ import annotations

import uuid

from django.db import models


class AuthoredPolicy(models.Model):
    """`is_active` False turns its own lenses and rules off; the policies it extends still run."""

    id = models.UUIDField(default=uuid.uuid4, editable=False, primary_key=True)
    name = models.SlugField(max_length=100, unique=True)
    label = models.CharField(max_length=200, blank=True)
    description = models.TextField(blank=True)
    extends = models.JSONField(default=list, blank=True)
    lenses = models.JSONField(default=list, blank=True)
    rules = models.JSONField(default=list, blank=True)
    rule_mode = models.CharField(max_length=20, blank=True, default="")
    capture = models.CharField(max_length=20, blank=True, default="")
    stream_mode = models.CharField(max_length=20, blank=True, default="")
    fail_mode = models.CharField(max_length=20, blank=True, default="")
    retention = models.JSONField(default=dict, blank=True)
    is_active = models.BooleanField(default=True)
    updated_by_id = models.CharField(max_length=64, blank=True)
    updated_at = models.DateTimeField(auto_now=True, db_index=True)

    # PolicyIn's fields: what a save replaces and what the loader builds the policy from.
    DEFINITION_FIELDS = (
        "label",
        "description",
        "extends",
        "lenses",
        "rules",
        "rule_mode",
        "capture",
        "stream_mode",
        "fail_mode",
        "retention",
    )

    class Meta:
        db_table = "django_ai_sdk_oversight_authored_policies"
        ordering = ["name"]
        verbose_name = "authored policy"
        verbose_name_plural = "authored policies"

    def __str__(self) -> str:
        return f"{self.name}{'' if self.is_active else ' (off)'}"

    def get_definition(self) -> dict:
        return {key: getattr(self, key) for key in self.DEFINITION_FIELDS}
