from __future__ import annotations

import ipaddress
import socket
from urllib.parse import urlparse

from django_ai_sdk.errors import UserError

_BLOCKED_HOSTNAMES = {"localhost", "metadata.google.internal"}
_BLOCKED_HOSTNAME_SUFFIXES = (".local", ".internal", ".localhost")


def validate_public_url(url: str) -> None:
    """Raise UserError when url points at a local, internal, non-public or unresolvable host."""
    resolve_public_address(url)


def resolve_public_address(url: str) -> str:
    """The address to connect to for url, IPv4 if any; UserError unless every address is public."""
    host = (urlparse(url).hostname or "").lower()
    if host in _BLOCKED_HOSTNAMES or host.endswith(_BLOCKED_HOSTNAME_SUFFIXES):
        raise UserError(f"{url!r} points at a local/internal hostname ({host!r})")
    addresses = get_host_addresses(host)
    if not addresses:
        raise UserError(f"{url!r} can't be resolved ({host!r})")
    for ip in addresses:
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
            raise UserError(f"{url!r} resolves to a non-public address ({ip})")
    ipv4 = [ip for ip in addresses if ip.version == 4]
    return str((ipv4 or addresses)[0])


def get_host_addresses(host: str) -> list[ipaddress.IPv4Address | ipaddress.IPv6Address]:
    try:
        return [ipaddress.ip_address(host)]
    except ValueError:
        pass
    try:
        infos = socket.getaddrinfo(host, None)
    except (socket.gaierror, UnicodeError):
        return []
    return [ipaddress.ip_address(str(info[4][0]).split("%")[0]) for info in infos]
