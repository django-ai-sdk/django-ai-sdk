from __future__ import annotations

import asyncio
import ipaddress
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING
from urllib.parse import urlparse

import httpx2
from mcp.client.auth.utils import (
    build_oauth_authorization_server_metadata_discovery_urls,
    build_protected_resource_metadata_discovery_urls,
    extract_resource_metadata_from_www_auth,
    handle_auth_metadata_response,
    handle_protected_resource_response,
)
from mcp.shared.auth import OAuthMetadata
from mcp.shared.auth_utils import check_resource_allowed
from pydantic import AnyHttpUrl

from django_ai_sdk.integrations.base import VendorRefusedConnection
from django_ai_sdk.logger import get_logger
from django_ai_sdk.utils import resolve_setting

if TYPE_CHECKING:
    from mcp.shared.auth import ProtectedResourceMetadata

logger = get_logger(__name__)

_cache: dict[str, tuple[float, OAuthDiscovery]] = {}


def _cache_ttl() -> int:
    return resolve_setting("AI_SDK_MCP_DISCOVERY_CACHE_TTL", 3600)


def _discovery_timeout() -> int:
    return resolve_setting("AI_SDK_MCP_DISCOVERY_TIMEOUT", 10)


def _allowed_issuer_domains() -> list[str] | None:
    return resolve_setting("AI_SDK_MCP_ALLOWED_ISSUER_DOMAINS")


def _is_unsafe_ip(ip_str: str) -> bool:
    try:
        ip = ipaddress.ip_address(ip_str)
    except ValueError:
        return True
    return ip.is_private or ip.is_loopback or ip.is_reserved or ip.is_link_local


async def _is_safe_url(url: str) -> bool:
    try:
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https"):
            return False
        hostname = parsed.hostname
        if not hostname:
            return False
        try:
            addrs = await asyncio.get_running_loop().getaddrinfo(hostname, None)
        except OSError:
            return False
        return not any(_is_unsafe_ip(str(addr[4][0])) for addr in addrs)
    except Exception:
        return False


async def _is_valid_issuer(issuer: str) -> bool:
    return await _is_safe_url(issuer)


@dataclass
class OAuthDiscovery:
    authorization_endpoint: str
    token_endpoint: str
    resource: str | None = None
    registration_endpoint: str | None = None


def get_origin(url: str) -> str:
    parsed = urlparse(url)
    return f"{parsed.scheme}://{parsed.netloc}"


def get_default_metadata(origin: str) -> OAuthMetadata:
    return OAuthMetadata(
        issuer=AnyHttpUrl(origin),
        authorization_endpoint=AnyHttpUrl(f"{origin}/authorize"),
        token_endpoint=AnyHttpUrl(f"{origin}/token"),
        registration_endpoint=AnyHttpUrl(f"{origin}/register"),
        response_types_supported=["code"],
    )


async def discover(
    mcp_url: str,
    expected_resource: str | None = None,
    allowed_issuer_domains: list[str] | None = None,
    use_cache: bool = True,
) -> OAuthDiscovery:
    now = time.monotonic()
    if use_cache and mcp_url in _cache:
        expires_at, cached = _cache[mcp_url]
        if now < expires_at:
            logger.debug("Discovery cache hit for %s", mcp_url)
            return cached

    if not await _is_safe_url(mcp_url):
        raise ValueError(f"Unsafe MCP URL: {mcp_url}")

    logger.info("Discovering OAuth for MCP server: %s", mcp_url)
    async with httpx2.AsyncClient(timeout=_discovery_timeout(), follow_redirects=False) as client:
        try:
            prm = await _fetch_protected_resource_metadata(client, mcp_url)
        except ValueError:
            logger.info("No protected-resource metadata for %s; using its origin", mcp_url)
            resource = None
            origin = get_origin(mcp_url)
            await _validate_issuers([origin], allowed_issuer_domains)
            try:
                asm = await _fetch_authorization_server_metadata(client, [origin], mcp_url)
            except ValueError:
                logger.info("No authorization-server metadata for %s; using default paths", origin)
                asm = get_default_metadata(origin)
        else:
            resource = str(prm.resource)
            if expected_resource and not check_resource_allowed(
                requested_resource=resource, configured_resource=expected_resource
            ):
                raise ValueError(f"Resource mismatch: expected {expected_resource}, got {resource}")
            auth_servers = [str(s) for s in prm.authorization_servers]
            logger.debug("Discovered %d authorization server(s) for %s", len(auth_servers), mcp_url)
            await _validate_issuers(auth_servers, allowed_issuer_domains)
            asm = await _fetch_authorization_server_metadata(client, auth_servers, mcp_url)
        await _validate_endpoints(asm, allowed_issuer_domains)

    result = OAuthDiscovery(
        authorization_endpoint=str(asm.authorization_endpoint),
        token_endpoint=str(asm.token_endpoint),
        resource=resource,
        registration_endpoint=str(asm.registration_endpoint) if asm.registration_endpoint else None,
    )

    if use_cache and _cache_ttl() > 0:
        _cache[mcp_url] = (now + _cache_ttl(), result)
        logger.debug("Cached discovery result for %s (TTL: %ds)", mcp_url, _cache_ttl())

    return result


async def _probe_www_auth(client: httpx2.AsyncClient, mcp_url: str) -> str | None:
    try:
        response = await client.post(
            mcp_url,
            json={"jsonrpc": "2.0", "method": "initialize", "params": {}, "id": 1},
        )
    except httpx2.HTTPError as e:
        logger.debug("Probe for resource metadata failed: %s", e)
        return None
    url = extract_resource_metadata_from_www_auth(response)
    if url and await _is_safe_url(url):
        return url
    return None


async def _fetch_protected_resource_metadata(
    client: httpx2.AsyncClient, mcp_url: str
) -> ProtectedResourceMetadata:
    www_auth_url = await _probe_www_auth(client, mcp_url)
    for url in build_protected_resource_metadata_discovery_urls(www_auth_url, mcp_url):
        if not await _is_safe_url(url):
            continue
        try:
            response = await client.get(url)
        except httpx2.HTTPError as e:
            logger.debug("Protected-resource metadata fetch failed for %s: %s", url, e)
            continue
        prm = await handle_protected_resource_response(response)
        if prm is not None:
            return prm
    raise VendorRefusedConnection(
        f"Could not find the sign-in setup of {urlparse(mcp_url).hostname or mcp_url}"
    )


async def _fetch_authorization_server_metadata(
    client: httpx2.AsyncClient, auth_servers: list[str], mcp_url: str
) -> OAuthMetadata:
    failed_issuers: list[str] = []
    for server_url in auth_servers:
        for url in build_oauth_authorization_server_metadata_discovery_urls(server_url, mcp_url):
            if not await _is_safe_url(url):
                continue
            try:
                response = await client.get(url)
            except httpx2.HTTPError as e:
                logger.debug("Auth-server metadata fetch failed for %s: %s", url, e)
                continue
            keep_trying, asm = await handle_auth_metadata_response(response)
            if asm is not None:
                logger.info("Successfully discovered OAuth metadata from %s", server_url)
                return asm
            if not keep_trying:
                break
        failed_issuers.append(server_url)

    logger.warning("No valid OAuth metadata found for %s; tried %s", mcp_url, failed_issuers)
    raise VendorRefusedConnection(
        f"The sign-in server of {urlparse(mcp_url).hostname or mcp_url} did not share its settings"
    )


def _issuer_domains(allowed_issuer_domains: list[str] | None) -> list[str] | None:
    return (
        allowed_issuer_domains if allowed_issuer_domains is not None else _allowed_issuer_domains()
    )


async def _validate_endpoints(asm: OAuthMetadata, allowed_issuer_domains: list[str] | None) -> None:
    """The token endpoint receives the client secret and the refresh token: every discovered
    endpoint must be https on a public host, like the issuer it came from.
    """
    endpoints = (asm.authorization_endpoint, asm.token_endpoint, asm.registration_endpoint)
    for endpoint in (str(e) for e in endpoints if e):
        if urlparse(endpoint).scheme != "https" or not await _is_safe_url(endpoint):
            raise ValueError(f"Unsafe OAuth endpoint: {endpoint}")
    if _issuer_domains(allowed_issuer_domains) is not None:
        token_host = urlparse(str(asm.token_endpoint)).netloc
        issuer_host = urlparse(str(asm.issuer)).netloc
        if token_host != issuer_host:
            raise ValueError(f"Token endpoint host {token_host} is not the issuer's {issuer_host}")


async def _validate_issuers(
    auth_servers: list[str], allowed_issuer_domains: list[str] | None
) -> None:
    domains_to_check = _issuer_domains(allowed_issuer_domains)
    for issuer in auth_servers:
        if not await _is_valid_issuer(issuer):
            raise ValueError(f"Invalid issuer format: {issuer}")

        if domains_to_check is not None:
            issuer_domain = urlparse(issuer).netloc
            normalized = {urlparse(d).netloc if "://" in d else d for d in domains_to_check}
            if issuer_domain not in normalized:
                logger.warning(
                    "Issuer %s not in allowed domains %s (defense-in-depth check)",
                    issuer_domain,
                    domains_to_check,
                )
                raise ValueError(f"Issuer {issuer_domain} not in allowed domains")


def clear_cache() -> None:
    _cache.clear()
