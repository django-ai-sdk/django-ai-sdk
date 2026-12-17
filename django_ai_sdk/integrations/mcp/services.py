from __future__ import annotations

import secrets
from typing import TYPE_CHECKING

import httpx2
from asgiref.sync import async_to_sync
from authlib.integrations.base_client.errors import OAuthError
from authlib.oauth2.client import OAuth2Client
from mcp.client.auth import OAuthRegistrationError
from mcp.client.auth.oauth2 import PKCEParameters
from mcp.client.auth.utils import handle_registration_response
from mcp.shared.auth import OAuthClientMetadata
from mcp.shared.auth_utils import resource_url_from_server_url
from pydantic import AnyUrl

from django_ai_sdk.errors import AiSdkError, ErrorCode, NotFound
from django_ai_sdk.integrations.base import VendorRefusedConnection
from django_ai_sdk.integrations.mcp.discovery import OAuthDiscovery, discover
from django_ai_sdk.integrations.mcp.models import MCPOAuthClient, MCPOAuthToken
from django_ai_sdk.logger import get_logger
from django_ai_sdk.utils import resolve_setting

if TYPE_CHECKING:
    from django_ai_sdk.integrations.mcp.schemas import (
        MCPIntegrationConfig,
        OAuthMCPIntegrationConfig,
    )
    from django_ai_sdk.types import UserType

logger = get_logger(__name__)


async def _mcp_config(server_name: str) -> MCPIntegrationConfig | None:
    from django_ai_sdk.integrations.mcp.loader import DynamicMCPIntegration
    from django_ai_sdk.integrations.registry import get_integrations

    integration = (await get_integrations([server_name])).get(server_name)
    return integration.config if isinstance(integration, DynamicMCPIntegration) else None


def build_pkce_params() -> tuple[str, str]:
    return PKCEParameters.generate().code_verifier, secrets.token_urlsafe(32)


def build_auth_url(
    discovery: OAuthDiscovery,
    client_id: str,
    redirect_uri: str,
    state: str,
    verifier: str,
    scope: str = "",
) -> str:
    client = OAuth2Client(None, client_id=client_id, code_challenge_method="S256")
    auth_url, _state = client.create_authorization_url(
        discovery.authorization_endpoint,
        state=state,
        code_verifier=verifier,
        redirect_uri=redirect_uri,
        scope=scope,
        resource=discovery.resource,
    )
    return auth_url


async def get_or_register_client(
    server_name: str, redirect_uri: str, discovery: OAuthDiscovery
) -> tuple[str, str]:
    server = await _mcp_config(server_name)
    if not server or server.type != "oauth":
        raise NotFound(f"Server {server_name!r} not found or not OAuth type")

    if server.client_id:
        return server.client_id, server.client_secret.get_secret_value()

    oauth_client, created = await MCPOAuthClient.objects.aget_or_create(
        server_name=server_name,
        defaults={"redirect_uri": redirect_uri},
    )
    if not created and oauth_client.client_id:
        if oauth_client.redirect_uri == redirect_uri:
            return oauth_client.client_id, oauth_client.get_client_secret()
        # The IdP would reject the stale redirect_uri forever; re-register.
        logger.info(
            "Redirect URI changed for %r (%r -> %r) — re-registering OAuth client",
            server_name,
            oauth_client.redirect_uri,
            redirect_uri,
        )

    if not discovery.registration_endpoint:
        raise AiSdkError(
            f"Server {server_name!r} has no registration_endpoint; "
            "provide static client_id/client_secret instead.",
            ErrorCode.CONFIGURATION_ERROR,
        )

    client_metadata = OAuthClientMetadata(
        client_name=resolve_setting("AI_SDK_MCP_CLIENT_NAME", "MCP OAuth Client"),
        redirect_uris=[AnyUrl(redirect_uri)],
        grant_types=["authorization_code", "refresh_token"],
        response_types=["code"],
        application_type="web",
    )
    async with httpx2.AsyncClient(timeout=10) as http_client:
        reg_response = await http_client.post(
            discovery.registration_endpoint,
            json=client_metadata.model_dump(by_alias=True, mode="json", exclude_none=True),
            headers={"Content-Type": "application/json"},
        )
    vendor = server.label or server_name.title()
    if reg_response.status_code not in (200, 201):
        raise VendorRefusedConnection(
            f"{vendor} refused the sign-in setup: {get_refusal_reason(reg_response)}"
        )
    try:
        client_info = await handle_registration_response(reg_response)
    except OAuthRegistrationError as e:
        raise VendorRefusedConnection(
            f"{vendor} answered the sign-in setup with a reply that could not be read"
        ) from e

    client_id = client_info.client_id
    client_secret = client_info.client_secret or ""
    if not client_id:
        raise ValueError("No client_id in registration response")

    logger.info("Dynamically registered client for %r: client_id=%s", server_name, client_id)
    oauth_client.set_credentials(client_id, client_secret)
    oauth_client.redirect_uri = redirect_uri
    await oauth_client.asave()
    return client_id, client_secret


def get_refusal_reason(response: httpx2.Response) -> str:
    try:
        body = response.json()
    except ValueError:
        body = None
    if isinstance(body, dict):
        reason = body.get("error_description") or body.get("error")
        if isinstance(reason, str) and reason:
            return reason
    return f"{response.status_code} {response.reason_phrase}".strip()


async def exchange_token(
    token_endpoint: str,
    code: str,
    redirect_uri: str,
    verifier: str,
    client_id: str,
    client_secret: str = "",
    resource: str | None = None,
) -> dict:
    from django_ai_sdk.integrations.mcp.loader import build_oauth_client

    client = build_oauth_client(client_id, client_secret)
    try:
        async with client:
            token = await client.fetch_token(
                token_endpoint,
                grant_type="authorization_code",
                code=code,
                redirect_uri=redirect_uri,
                code_verifier=verifier,
                resource=resource,
            )
    except (OAuthError, ValueError) as e:
        raise ValueError(str(e)) from e
    if not token.get("access_token"):
        raise ValueError("Token endpoint response missing access_token")
    return dict(token)


async def store_token(user: UserType, server_name: str, token_response: dict) -> MCPOAuthToken:
    if not user:
        raise ValueError("User required to store token")

    token_obj, _ = await MCPOAuthToken.objects.aget_or_create(user=user, server_name=server_name)
    token_obj.set_tokens(token_response)
    await token_obj.asave()
    logger.info("Stored token for %r user=%s", server_name, user)
    return token_obj


async def refresh_access_token(server_name: str, *, user: UserType) -> MCPOAuthToken:
    if not user:
        raise ValueError("User required")

    from django_ai_sdk.integrations.mcp.loader import refresh_oauth_token

    try:
        token_obj = await MCPOAuthToken.objects.aget(user=user, server_name=server_name)
    except MCPOAuthToken.DoesNotExist:
        raise ValueError(f"No token for server {server_name!r}") from None

    server = await _mcp_config(server_name)
    if not server or server.type != "oauth":
        raise NotFound(f"Server {server_name!r} not found or not OAuth type")

    refreshed = await refresh_oauth_token(token_obj, server)
    if refreshed is None:
        raise ValueError(f"Token refresh failed for {server_name!r}")
    logger.info("Refreshed OAuth token for %r user=%s", server_name, user)
    return refreshed


async def get_oauth_discovery(server_name: str) -> OAuthDiscovery:
    server = await _mcp_config(server_name)
    if not server or server.type != "oauth":
        raise NotFound(f"Server {server_name!r} not found or not OAuth type")
    return await discover_oauth_endpoints(server)


async def discover_oauth_endpoints(config: OAuthMCPIntegrationConfig) -> OAuthDiscovery:
    if config.authorization_endpoint and config.token_endpoint:
        return OAuthDiscovery(
            authorization_endpoint=config.authorization_endpoint,
            token_endpoint=config.token_endpoint,
            resource=resource_url_from_server_url(config.url),
        )

    return await discover(config.oauth_discovery_url or config.url)


refresh_access_token_sync = async_to_sync(refresh_access_token)
