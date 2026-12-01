from __future__ import annotations

from http import HTTPStatus

import httpx2
from asgiref.sync import sync_to_async
from django.http import HttpRequest, HttpResponseRedirect, JsonResponse
from django.utils.http import url_has_allowed_host_and_scheme

from django_ai_sdk.http_errors import HTTP_ERRORS
from django_ai_sdk.integrations.mcp import services as mcp_service
from django_ai_sdk.integrations.mcp.discovery import discover
from django_ai_sdk.integrations.mcp.loader import (
    _K_FLOW,
    DynamicMCPIntegration,
    resolve_client_credentials,
)
from django_ai_sdk.integrations.mcp.schemas import OAuthMCPIntegrationConfig
from django_ai_sdk.logger import get_logger
from django_ai_sdk.utils import resolve_setting

logger = get_logger(__name__)


class OAuthCallbackError(Exception):
    def __init__(self, message: str, http_status: int = 400) -> None:
        self.message = message
        self.http_status = http_status


async def _get_oauth_integration(server_name: str) -> DynamicMCPIntegration | None:
    from django_ai_sdk.integrations.registry import get_integrations

    integration = (await get_integrations([server_name])).get(server_name)
    if not isinstance(integration, DynamicMCPIntegration) or not isinstance(
        integration.config, OAuthMCPIntegrationConfig
    ):
        return None
    return integration


async def _validate_callback_params(
    request: HttpRequest, server_name: str
) -> tuple[str, str, str | None, str | None, DynamicMCPIntegration]:
    if error := request.GET.get("error"):
        desc = request.GET.get("error_description", "")
        logger.error("OAuth error for %r: %s — %s", server_name, error, desc)
        raise OAuthCallbackError(f"{error}: {desc}")

    code = request.GET.get("code")
    state = request.GET.get("state")
    if not code or not state:
        raise OAuthCallbackError("Missing code or state")

    flow = request.session.get(_K_FLOW.format(server_name, state))
    if not flow:
        raise OAuthCallbackError("State mismatch")

    verifier = flow.get("verifier")
    if not verifier:
        raise OAuthCallbackError("Missing code verifier")

    token_endpoint = flow.get("token_endpoint")
    resource = flow.get("resource")

    integration = await _get_oauth_integration(server_name)
    if integration is None:
        raise OAuthCallbackError("Server not found or not OAuth type", http_status=404)

    return code, verifier, token_endpoint, resource, integration


async def _resolve_token_endpoint(
    config: OAuthMCPIntegrationConfig, session_endpoint: str | None
) -> str:
    if session_endpoint:
        return session_endpoint
    if config.token_endpoint:
        return config.token_endpoint
    try:
        discovery = await discover(config.oauth_discovery_url or config.url)
    except (httpx2.HTTPError, ValueError) as e:
        logger.exception("Token endpoint discovery failed for %r", config.url)
        raise OAuthCallbackError("Cannot determine token endpoint", http_status=500) from e
    return discovery.token_endpoint


async def oauth_callback(
    request: HttpRequest, server_name: str
) -> HttpResponseRedirect | JsonResponse:
    user = await request.auser()

    if not user.is_authenticated:
        return JsonResponse({"error": "Not authenticated"}, status=HTTPStatus.UNAUTHORIZED)

    try:
        code, verifier, raw_endpoint, resource, integration = await _validate_callback_params(
            request, server_name
        )
        config = integration.config
        if not isinstance(config, OAuthMCPIntegrationConfig):
            return JsonResponse(
                {"error": f"Server '{server_name}' is not an OAuth integration"},
                status=HTTPStatus.BAD_REQUEST,
            )
        client_id, client_secret = await resolve_client_credentials(server_name, config)

        request.session.pop(_K_FLOW.format(server_name, request.GET["state"]), None)
        await sync_to_async(request.session.save)()

        token_endpoint = await _resolve_token_endpoint(config, raw_endpoint)
        redirect_uri = request.build_absolute_uri(request.path)

        try:
            token_response = await mcp_service.exchange_token(
                token_endpoint=token_endpoint,
                code=code,
                redirect_uri=redirect_uri,
                verifier=verifier,
                client_id=client_id,
                client_secret=client_secret,
                resource=resource,
            )
            await mcp_service.store_token(
                user=user, server_name=server_name, token_response=token_response
            )
        except (*HTTP_ERRORS, ValueError):
            logger.exception("Token exchange/store failed for %r", server_name)
            return JsonResponse({"error": "Token exchange failed"}, status=500)

        await integration.reconnect(user)

        success_url = resolve_setting("AI_SDK_MCP_OAUTH_SUCCESS_URL", "/")
        if not url_has_allowed_host_and_scheme(success_url, allowed_hosts={request.get_host()}):
            success_url = "/"
        sep = "&" if "?" in success_url else "?"
        return HttpResponseRedirect(f"{success_url}{sep}connected={server_name}")

    except OAuthCallbackError as e:
        return JsonResponse({"error": e.message}, status=e.http_status)
    except Exception:
        logger.exception("Unexpected error in OAuth callback for %r", server_name)
        return JsonResponse({"error": "Unexpected error"}, status=500)
