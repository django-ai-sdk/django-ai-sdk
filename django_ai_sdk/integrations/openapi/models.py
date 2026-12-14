from __future__ import annotations

from typing import Any
from urllib.parse import urlparse

from django.conf import settings
from django.core.exceptions import ValidationError
from django.db import models

from django_ai_sdk.errors import UserError
from django_ai_sdk.integrations.openapi.spec import default_base_url, operations, parse
from django_ai_sdk.integrations.secrets import decrypt, encrypt
from django_ai_sdk.integrations.security import validate_public_url


class OpenAPIIntegrationConfig(models.Model):
    """
    A REST API as an integration, described by its OpenAPI spec.

    Each operation of the spec (or of `operations`, when set) becomes a tool.
    The spec is read on save into `tools`; a spec that can't work is refused
    there, so a saved row is exactly what the model gets.
    The key goes along with every call, as a header or query parameter; it is
    one shared key, or each person's own (`key_mode="per_user"`, stored in
    OpenAPICredential through connect()).
    """

    KEY_MODES = [
        ("none", "No key"),
        ("shared", "One shared key"),
        ("per_user", "Each person's own key"),
    ]
    KEY_LOCATIONS = [("header", "Header"), ("query", "Query parameter")]

    name = models.SlugField(
        unique=True, help_text="Registry key, e.g. 'wiki'. Prefixes the tool names."
    )
    label = models.CharField(max_length=200, blank=True)
    hint = models.TextField(
        blank=True,
        help_text="What the API holds, prepended to every tool's description.",
    )
    spec = models.TextField(blank=True, help_text="The OpenAPI 3 spec, as JSON or YAML.")
    base_url = models.URLField(
        blank=True, help_text="Where the API lives; empty uses the spec's first server."
    )
    operations = models.JSONField(
        default=list, blank=True, help_text="Operation ids to offer; empty = all."
    )
    headers = models.JSONField(
        default=dict, blank=True, help_text="Sent with every call, e.g. an API version."
    )
    key_mode = models.CharField(max_length=20, choices=KEY_MODES, default="shared")
    key_location = models.CharField(max_length=20, choices=KEY_LOCATIONS, default="header")
    key_name = models.CharField(
        max_length=100, default="Authorization", help_text="The header or query parameter."
    )
    key_prefix = models.CharField(
        max_length=50, blank=True, default="Bearer ", help_text="Put before the key."
    )
    shared_key = models.TextField(blank=True, help_text="Encrypted. Only for key_mode='shared'.")
    server = models.URLField(
        editable=False, blank=True, help_text="Where calls go: base_url, or the spec's server."
    )
    tools = models.JSONField(
        default=list, editable=False, help_text="The operations read from the spec on save."
    )
    enabled = models.BooleanField(
        default=True, help_text="Unchecking removes it from the registry immediately."
    )
    owner = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        null=True,
        blank=True,
        on_delete=models.CASCADE,
        related_name="openapi_integrations",
        help_text="Only this user may use the API; empty is everyone's.",
    )
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    owner_id: int | None

    class Meta:
        app_label = "django_ai_sdk_openapi"
        verbose_name = "OpenAPI integration"

    def __str__(self) -> str:
        return self.name

    def clean(self) -> None:
        try:
            self.read_spec()
        except UserError as exc:
            raise ValidationError(str(exc)) from exc

    def save(self, *args: Any, **kwargs: Any) -> None:
        self.read_spec()
        super().save(*args, **kwargs)

    def read_spec(self) -> None:
        """Read the spec into `server` and `tools`. Raises UserError when it can't work."""
        spec = parse(self.spec)
        self.server = self.base_url or default_base_url(spec)
        if urlparse(self.server).scheme != "https":
            raise UserError("Set the API's https address, or a spec with a server.")
        validate_public_url(self.server)
        ops = operations(spec, self.operations)
        if not ops:
            raise UserError("The spec has none of the chosen operations.")
        self.tools = [op.to_dict() for op in ops]

    def set_shared_key(self, key: str) -> None:
        self.shared_key = encrypt(key) if key else ""

    def get_shared_key(self) -> str:
        return decrypt(self.shared_key, label=f"the shared key of {self.name!r}")

    def to_integration(self) -> Any:
        """This row as an integration; one without a shared key needs setup, never raises."""
        from django_ai_sdk.integrations.openapi.loader import OpenAPIIntegration

        integration = OpenAPIIntegration(self)
        integration.owner_id = self.owner_id
        return integration


class OpenAPICredential(models.Model):
    """One person's own key for an OpenAPI integration with key_mode='per_user'."""

    user_id: int
    user = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name="openapi_credentials",
    )
    integration_name = models.CharField(max_length=100)
    key = models.TextField(help_text="Encrypted.")
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        app_label = "django_ai_sdk_openapi"
        verbose_name = "OpenAPI key"
        constraints = [
            models.UniqueConstraint(
                fields=["user", "integration_name"], name="openapi_credential_unique"
            )
        ]

    def __str__(self) -> str:
        return f"{self.integration_name} key of user {self.user_id}"

    def set_key(self, key: str) -> None:
        self.key = encrypt(key) if key else ""

    def get_key(self) -> str:
        return decrypt(self.key, label=f"a key for {self.integration_name!r}")
