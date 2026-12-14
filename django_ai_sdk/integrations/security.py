"""Keeps a URL staff type in off local and internal hosts, so a key or token
can't be pointed at the app's own network."""

from __future__ import annotations

import ipaddress
import socket
from urllib.parse import urlparse

from django_ai_sdk.errors import UserError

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
