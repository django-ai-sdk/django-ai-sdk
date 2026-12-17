from __future__ import annotations

from typing import Any
from urllib.parse import urlparse

from django.conf import settings
from django.core.exceptions import ValidationError
from django.db import models

from django_ai_sdk.errors import UserError
from django_ai_sdk.integrations.models import is_integration_name_taken
from django_ai_sdk.integrations.openapi.spec import (
    Operation,
    default_base_url,
    operations,
    parse,
)
from django_ai_sdk.integrations.rows import UserOwnedModel
from django_ai_sdk.integrations.secrets import decrypt, encrypt
from django_ai_sdk.integrations.security import validate_public_url


class OpenAPIIntegrationConfig(UserOwnedModel):
    """A REST API as an integration: each operation of its OpenAPI spec a tool."""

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
    key_location = models.CharField(max_length=20, choices=KEY_LOCATIONS, default="header")
    key_name = models.CharField(
        max_length=100, default="Authorization", help_text="The header or query parameter."
    )
    key_prefix = models.CharField(
        max_length=50, blank=True, default="Bearer ", help_text="Put before the key."
    )
    key = models.TextField(blank=True, help_text="Encrypted. Empty for an open API.")
    enabled = models.BooleanField(
        default=True, help_text="Unchecking removes it from the registry immediately."
    )
    owner = models.ForeignKey(
        str(settings.AUTH_USER_MODEL),
        null=True,
        blank=True,
        on_delete=models.CASCADE,
        related_name="openapi_integrations",
        help_text="Empty shares the API with everyone; otherwise only its owner uses it.",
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
        if self.name and is_integration_name_taken(self.name, row=self):
            raise ValidationError(
                {"name": f"{self.name!r} is already the name of another integration."}
            )
        try:
            self.read_spec()
        except UserError as exc:
            raise ValidationError(str(exc)) from exc

    def save(self, *args: Any, **kwargs: Any) -> None:
        self.read_spec()
        super().save(*args, **kwargs)

    def resolve(self) -> tuple[str, list[Operation]]:
        """Where calls go (base_url, else the spec's first server) and the operations."""
        if not isinstance(self.operations, list) or not all(
            isinstance(name, str) for name in self.operations
        ):
            raise UserError('List the operations by id, e.g. ["getPage"].')
        spec = parse(self.spec)
        return self.base_url or default_base_url(spec), operations(spec, self.operations)

    def read_spec(self) -> None:
        """Raises UserError unless the spec can work: an https address and operations.

        The address must be public when the row is new or its spec or base_url changed.
        """
        server, ops = self.resolve()
        if urlparse(server).scheme != "https":
            raise UserError("Set the API's https address, or a spec with a server.")
        if self.has_changed("spec", "base_url"):
            validate_public_url(server)
        if not ops:
            raise UserError("The spec has none of the chosen operations.")

    def set_key(self, key: str) -> None:
        self.key = encrypt(key)

    def get_key(self) -> str:
        return decrypt(self.key, label=f"the key of {self.name!r}") if self.key else ""

    def to_integration(self) -> Any:
        """This row as an integration; a bad spec needs setup."""
        from django_ai_sdk.integrations.openapi.loader import OpenAPIIntegration

        integration = OpenAPIIntegration(self)
        integration.owner_id = self.owner_id
        return integration
