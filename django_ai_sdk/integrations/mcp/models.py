from __future__ import annotations

import ipaddress
import socket
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any, ClassVar, Self
from urllib.parse import urlparse

from django.conf import settings
from django.db import models
from django.db.models import Q
from django.utils import timezone as tz

from django_ai_sdk.errors import UserError
from django_ai_sdk.integrations.base import UserOwned, is_superuser
from django_ai_sdk.integrations.secrets import decrypt, encrypt
from django_ai_sdk.logger import get_logger

if TYPE_CHECKING:
    from django_ai_sdk.types import UserType

logger = get_logger(__name__)

_BLOCKED_HOSTNAMES = {"localhost", "metadata.google.internal"}
_BLOCKED_HOSTNAME_SUFFIXES = (".local", ".internal", ".localhost")


def _validate_public_url(url: str) -> None:
    host = (urlparse(url).hostname or "").lower()
    if host in _BLOCKED_HOSTNAMES or host.endswith(_BLOCKED_HOSTNAME_SUFFIXES):
        raise UserError(f"{url!r} points at a local/internal hostname ({host!r})")
    for ip in _resolve(host):
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
            raise UserError(f"{url!r} resolves to a non-public address ({ip})")


def _resolve(host: str) -> list[ipaddress.IPv4Address | ipaddress.IPv6Address]:
    try:
        return [ipaddress.ip_address(host)]
    except ValueError:
        pass
    try:
        infos = socket.getaddrinfo(host, None)
    except (socket.gaierror, UnicodeError):
        return []
    return [ipaddress.ip_address(str(info[4][0]).split("%")[0]) for info in infos]


class MCPOAuthToken(models.Model):
    user_id: int
    user = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name="mcp_oauth_tokens",
    )
    server_name = models.CharField(max_length=100)
    access_token = models.TextField()
    refresh_token = models.TextField(blank=True)
    token_type = models.CharField(max_length=50, default="Bearer")
    expires_at = models.DateTimeField(null=True, blank=True)
    scope = models.TextField(blank=True)

    class Meta:
        app_label = "django_ai_sdk_mcp"
        unique_together = ("user", "server_name")

    def __str__(self) -> str:
        return f"{self.user}:{self.server_name}"

    def set_tokens(self, token_response: dict[str, Any]) -> None:
        if access := token_response.get("access_token"):
            self.access_token = encrypt(access)
        else:
            logger.warning("set_tokens called without access_token for %s", self)
        if refresh := token_response.get("refresh_token"):
            self.refresh_token = encrypt(refresh)
        self.token_type = token_response.get("token_type", "Bearer")
        self.scope = token_response.get("scope", "")
        if expires_in := token_response.get("expires_in"):
            self.expires_at = tz.now() + timedelta(seconds=int(expires_in))
        elif ts := token_response.get("expires_at"):
            if isinstance(ts, (int, float)):
                self.expires_at = datetime.fromtimestamp(ts, tz=UTC)
        else:
            self.expires_at = None

    def get_access_token(self) -> str:
        return decrypt(
            self.access_token,
            label=f"MCPOAuthToken {self.server_name!r} access token of user {self.user_id}",
        )

    def get_refresh_token(self) -> str:
        return decrypt(
            self.refresh_token,
            label=f"MCPOAuthToken {self.server_name!r} refresh token of user {self.user_id}",
        )

    def is_expired(self) -> bool:
        return bool(self.expires_at and self.expires_at <= tz.now() + timedelta(seconds=60))


class MCPOAuthClient(models.Model):
    server_name = models.CharField(max_length=100, primary_key=True)
    client_id = models.CharField(max_length=500)
    client_secret = models.TextField(blank=True)
    redirect_uri = models.URLField()
    registered_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        app_label = "django_ai_sdk_mcp"

    def __str__(self) -> str:
        return f"OAuthClient({self.server_name})"

    def set_credentials(self, client_id: str, client_secret: str) -> None:
        self.client_id = client_id
        self.client_secret = encrypt(client_secret) if client_secret else ""

    def get_client_secret(self) -> str:
        return decrypt(
            self.client_secret, label=f"MCPOAuthClient {self.server_name!r} client_secret"
        )


class MCPServerQuerySet(models.QuerySet["MCPServerConfig"]):
    def usable_by(self, user: UserType) -> Self:
        if is_superuser(user):
            return self
        if user is None or not user.is_authenticated:
            return self.filter(owner=None)
        return self.filter(Q(owner=None) | Q(owner=user))


if TYPE_CHECKING:

    class MCPServerManager(models.Manager["MCPServerConfig"]):
        def get_queryset(self) -> MCPServerQuerySet: ...
        def usable_by(self, user: UserType) -> MCPServerQuerySet: ...

else:
    MCPServerManager = models.Manager.from_queryset(MCPServerQuerySet)


class MCPServerConfig(UserOwned, models.Model):
    """One MCP server declared as data; never overrides an installed-app integration."""

    AUTH_CHOICES = [
        ("static", "No auth"),
        ("token", "Shared token"),
        ("oauth", "OAuth 2.1"),
    ]

    name = models.SlugField(
        unique=True, help_text="Registry key, e.g. 'zendesk'. Must be URL-safe."
    )
    label = models.CharField(max_length=200, blank=True)
    hint = models.TextField(
        blank=True,
        help_text=(
            "What this server's data actually is, e.g. 'Company wiki, HR docs, and "
            "engineering runbooks.' Prepended to every tool's description so the "
            "model knows when to reach for it, not just that it exists."
        ),
    )
    url = models.URLField()
    auth = models.CharField(max_length=20, choices=AUTH_CHOICES, default="static")
    token = models.TextField(blank=True, help_text="Encrypted. Only used when auth='token'.")
    client_id = models.CharField(max_length=500, blank=True)
    client_secret = models.TextField(
        blank=True, help_text="Encrypted. Only used when auth='oauth'."
    )
    scope = models.CharField(max_length=500, blank=True)
    oauth_discovery_url = models.URLField(blank=True)
    authorization_endpoint = models.URLField(blank=True)
    token_endpoint = models.URLField(blank=True)
    tools = models.JSONField(default=list, blank=True, help_text="Tool allow-list; empty = all.")
    enabled = models.BooleanField(
        default=True, help_text="Unchecking removes it from the registry immediately."
    )
    owner = models.ForeignKey(
        str(settings.AUTH_USER_MODEL),
        null=True,
        blank=True,
        on_delete=models.CASCADE,
        related_name="mcp_servers",
        help_text="Empty shares the server with everyone; otherwise only its owner uses it.",
    )
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    owner_id: int | None

    objects: ClassVar[MCPServerManager] = MCPServerManager()

    class Meta:
        app_label = "django_ai_sdk_mcp"
        verbose_name = "MCP server"

    def __str__(self) -> str:
        return self.name

    def save(self, *args: Any, **kwargs: Any) -> None:
        _validate_public_url(self.url)
        super().save(*args, **kwargs)

    def set_token(self, token: str) -> None:
        self.token = encrypt(token) if token else ""

    def get_token(self) -> str:
        return decrypt(self.token, label=f"MCPServerConfig {self.name!r} token")

    def set_client_secret(self, client_secret: str) -> None:
        self.client_secret = encrypt(client_secret) if client_secret else ""

    def get_client_secret(self) -> str:
        return decrypt(self.client_secret, label=f"MCPServerConfig {self.name!r} client_secret")

    def to_integration(self) -> Any:
        """Build this row's ``DynamicMCPIntegration``; a bad row needs setup, never raises."""
        from django_ai_sdk.integrations.mcp.loader import (
            DynamicMCPIntegration,
            build_mcp_config_safe,
        )

        config, needs_setup = build_mcp_config_safe(
            auth=self.auth,
            url=self.url,
            label=self.label or self.name.title(),
            hint=self.hint,
            tools=list(self.tools or []),
            scope=self.scope,
            client_id=self.client_id,
            client_secret=self.get_client_secret(),
            oauth_discovery_url=self.oauth_discovery_url,
            authorization_endpoint=self.authorization_endpoint,
            token_endpoint=self.token_endpoint,
            token=self.get_token(),
        )
        integration = DynamicMCPIntegration(
            self.name, config, needs_setup=needs_setup, intended_kind=self.auth
        )
        integration.owner_id = self.owner_id
        return integration
