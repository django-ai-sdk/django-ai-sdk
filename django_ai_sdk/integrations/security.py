"""Shared by the integrations that store secrets or call hosts staff type in.

`validate_public_url` keeps a configured URL off local and internal hosts, so a
key can't be pointed at the app's own network. `encrypt`/`decrypt` store
secrets with a key derived from SECRET_KEY.
"""

from __future__ import annotations

import base64
import hashlib
import ipaddress
import socket
from typing import TYPE_CHECKING
from urllib.parse import urlparse

from django.conf import settings

from django_ai_sdk.errors import UserError
from django_ai_sdk.logger import get_logger

if TYPE_CHECKING:
    from cryptography.fernet import Fernet

logger = get_logger(__name__)

_BLOCKED_HOSTNAMES = {"localhost", "metadata.google.internal"}
_BLOCKED_HOSTNAME_SUFFIXES = (".local", ".internal", ".localhost")


def validate_public_url(url: str) -> None:
    """Raise UserError when url points at a local, internal or non-public host."""
    host = (urlparse(url).hostname or "").lower()
    if host in _BLOCKED_HOSTNAMES or host.endswith(_BLOCKED_HOSTNAME_SUFFIXES):
        raise UserError(f"{url!r} points at a local/internal hostname ({host!r})")
    for ip in resolve(host):
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
            raise UserError(f"{url!r} resolves to a non-public address ({ip})")


def resolve(host: str) -> list[ipaddress.IPv4Address | ipaddress.IPv6Address]:
    try:
        return [ipaddress.ip_address(host)]
    except ValueError:
        pass
    try:
        infos = socket.getaddrinfo(host, None)
    except (socket.gaierror, UnicodeError):
        return []
    return [ipaddress.ip_address(str(info[4][0]).split("%")[0]) for info in infos]


def get_fernet() -> Fernet:
    from cryptography.fernet import Fernet

    secret = settings.SECRET_KEY
    if isinstance(secret, str):
        secret = secret.encode()
    return Fernet(base64.urlsafe_b64encode(hashlib.sha256(secret).digest()))


def encrypt(value: str) -> str:
    return get_fernet().encrypt(value.encode()).decode() if value else ""


def decrypt(value: str, what: str, *args: object) -> str:
    """The stored secret, or "" when there is none or it can't be decrypted."""
    from cryptography.fernet import InvalidToken

    if not value:
        return ""
    try:
        return get_fernet().decrypt(value.encode()).decode()
    except InvalidToken:
        logger.error(f"Failed to decrypt {what}", *args)
        return ""
