from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from django.apps import apps as django_apps
from django.conf import settings
from django.core.exceptions import ValidationError
from django.db import models

from django_ai_sdk.integrations.base import UserOwned
from django_ai_sdk.integrations.messaging import Recipient
from django_ai_sdk.integrations.registry import get_registered_integration, invalidate_db_rows_cache
from django_ai_sdk.integrations.secrets import decrypt, encrypt
from django_ai_sdk.logger import get_logger

if TYPE_CHECKING:
    from django_ai_sdk.integrations.base import Integration

logger = get_logger(__name__)


def is_integration_name_taken(name: str, *, row: models.Model | None = None) -> bool:
    """Whether an installed app, an account, an MCP server or an API other than row uses name."""
    if get_registered_integration(name) is not None:
        return True
    row_models: list[type[models.Model]] = [IntegrationAccount]
    if django_apps.is_installed("django_ai_sdk.integrations.mcp"):
        from django_ai_sdk.integrations.mcp.models import MCPServerConfig

        row_models.append(MCPServerConfig)
    if django_apps.is_installed("django_ai_sdk.integrations.openapi"):
        from django_ai_sdk.integrations.openapi.models import OpenAPIIntegrationConfig

        row_models.append(OpenAPIIntegrationConfig)
    for model in row_models:
        rows = model._default_manager.filter(name=name)
        if isinstance(row, model) and row.pk is not None:
            rows = rows.exclude(pk=row.pk)
        if rows.exists():
            return True
    return False


class IntegrationAccount(UserOwned, models.Model):
    integration_type = models.CharField(
        max_length=100,
        help_text="Name of the code-registered integration this account runs, e.g. 'telegram'.",
    )
    name = models.SlugField(
        unique=True,
        help_text="Registry key and URL part, e.g. 'telegram-support'. Must be URL-safe.",
    )
    label = models.CharField(max_length=200, blank=True)
    secrets = models.TextField(
        blank=True,
        help_text="Encrypted JSON with the keys of an AI_SDK_INTEGRATIONS entry.",
    )
    enabled = models.BooleanField(
        default=True, help_text="Unchecking removes it from the registry immediately."
    )
    owner = models.ForeignKey(
        str(settings.AUTH_USER_MODEL),
        null=True,
        blank=True,
        on_delete=models.SET_NULL,
        related_name="integration_accounts",
    )
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    owner_id: int | None

    decrypted_secrets: dict[str, Any] | None = None

    class Meta:
        app_label = "django_ai_sdk"
        ordering = ["name"]
        verbose_name = "Integration account"
        verbose_name_plural = "Integration accounts"

    def __str__(self) -> str:
        return self.name

    def __getstate__(self) -> dict[str, Any]:
        state = super().__getstate__()
        state.pop("decrypted_secrets", None)
        return state

    def clean(self) -> None:
        super().clean()
        errors: dict[str, str] = {}
        if self.integration_type and get_registered_integration(self.integration_type) is None:
            errors["integration_type"] = (
                f"No installed app registers an integration named {self.integration_type!r}."
            )
        if self.name and self.is_name_taken():
            errors["name"] = f"{self.name!r} is already the name of another integration."
        if errors:
            raise ValidationError(errors)

    def is_name_taken(self) -> bool:
        return is_integration_name_taken(self.name, row=self)

    def get_secrets(self) -> dict[str, Any]:
        if self.decrypted_secrets is None:
            self.decrypted_secrets = self.read_secrets()
        return dict(self.decrypted_secrets)

    def read_secrets(self) -> dict[str, Any]:
        text = decrypt(self.secrets, label=f"IntegrationAccount {self.name!r} secrets")
        if not text:
            return {}
        try:
            values = json.loads(text)
        except ValueError:
            logger.error("IntegrationAccount %r holds secrets that are not JSON", self.name)
            return {}
        if not isinstance(values, dict):
            logger.error("IntegrationAccount %r holds secrets that are not an object", self.name)
            return {}
        return {str(key).upper(): value for key, value in values.items()}

    def set_secrets(self, values: dict[str, Any]) -> None:
        self.secrets = encrypt(json.dumps(values)) if values else ""
        self.decrypted_secrets = None

    def to_integration(self) -> Integration | None:
        registered = get_registered_integration(self.integration_type)
        if registered is None:
            logger.warning(
                "IntegrationAccount %r runs %r, which no installed app registers; "
                "add that integration's app to INSTALLED_APPS",
                self.name,
                self.integration_type,
            )
            return None
        try:
            integration = type(registered)()
        except TypeError:
            logger.exception(
                "IntegrationAccount %r: %s cannot be built without arguments",
                self.name,
                type(registered).__name__,
            )
            return None
        integration.name = self.name
        integration.label = self.label or registered.label
        integration.account = self
        integration.owner_id = self.owner_id
        return integration


class LinkedAccount(models.Model):
    user = models.ForeignKey(
        settings.AUTH_USER_MODEL, on_delete=models.CASCADE, related_name="linked_accounts"
    )
    integration_name = models.CharField(
        max_length=100, help_text="Registry name, e.g. 'telegram' or 'telegram-support'."
    )
    external_user_id = models.CharField(max_length=100, help_text="Their id on the platform.")
    conversation_id = models.CharField(
        max_length=100,
        blank=True,
        help_text="Their direct chat with the bot; empty messages external_user_id.",
    )
    display_name = models.CharField(max_length=200, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    user_id: int

    class Meta:
        app_label = "django_ai_sdk"
        ordering = ["-created_at"]
        verbose_name = "Linked account"
        verbose_name_plural = "Linked accounts"
        constraints = [
            models.UniqueConstraint(
                fields=["integration_name", "external_user_id"],
                name="django_ai_sdk_linkedaccount_one_user_per_sender",
            )
        ]

    def __str__(self) -> str:
        return f"{self.integration_name}:{self.external_user_id}"

    def get_recipient(self) -> Recipient:
        return Recipient(
            integration=self.integration_name,
            conversation_id=self.conversation_id or self.external_user_id,
        )


def invalidate_cached_rows(**kwargs: Any) -> None:
    invalidate_db_rows_cache()
