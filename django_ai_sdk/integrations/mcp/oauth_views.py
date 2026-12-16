from __future__ import annotations

from http import HTTPStatus
from urllib.parse import urlencode

from django.http import HttpRequest, HttpResponse, HttpResponseRedirect, JsonResponse
from django.utils.http import url_has_allowed_host_and_scheme

from django_ai_sdk.errors import UserError
from django_ai_sdk.http_errors import HTTP_ERRORS
from django_ai_sdk.integrations.mcp.loader import DynamicMCPIntegration, get_return_url
from django_ai_sdk.integrations.mcp.schemas import OAuthMCPIntegrationConfig
from django_ai_sdk.logger import get_logger
from django_ai_sdk.utils import resolve_setting

logger = get_logger(__name__)


async def _get_oauth_integration(server_name: str) -> DynamicMCPIntegration | None:
    from django_ai_sdk.integrations.registry import get_integrations

    integration = (await get_integrations([server_name])).get(server_name)
    if not isinstance(integration, DynamicMCPIntegration) or not isinstance(
        integration.config, OAuthMCPIntegrationConfig
    ):
        return None
    return integration


def _redirect_to_app(request: HttpRequest, server_name: str, return_url: str) -> HttpResponse:
    if error := request.GET.get("error"):
        params = {"server": server_name, "error": error}
    else:
        params = {
            "server": server_name,
            "code": request.GET.get("code", ""),
            "state": request.GET["state"],
        }
    separator = "&" if "?" in return_url else "?"
    response = HttpResponse(status=HTTPStatus.FOUND)
    response["Location"] = f"{return_url}{separator}{urlencode(params)}"
    return response


async def oauth_callback(request: HttpRequest, server_name: str) -> HttpResponse:
    state = request.GET.get("state")
    if state and (return_url := get_return_url(state)):
        return _redirect_to_app(request, server_name, return_url)

    user = await request.auser()

    if not user.is_authenticated:
        return JsonResponse({"error": "Not authenticated"}, status=HTTPStatus.UNAUTHORIZED)

    if error := request.GET.get("error"):
        description = request.GET.get("error_description", "")
        logger.error("OAuth error for %r: %s — %s", server_name, error, description)
        return JsonResponse({"error": f"{error}: {description}"}, status=HTTPStatus.BAD_REQUEST)

    code = request.GET.get("code")
    if not code or not state:
        return JsonResponse({"error": "Missing code or state"}, status=HTTPStatus.BAD_REQUEST)

    integration = await _get_oauth_integration(server_name)
    if integration is None:
        return JsonResponse(
            {"error": "Server not found or not OAuth type"}, status=HTTPStatus.NOT_FOUND
        )

    try:
        await integration.complete(user, request=request, code=code, state=state)
    except UserError as e:
        return JsonResponse({"error": str(e)}, status=HTTPStatus.BAD_REQUEST)
    except (*HTTP_ERRORS, ValueError):
        logger.exception("Token exchange/store failed for %r", server_name)
        return JsonResponse(
            {"error": "Token exchange failed"}, status=HTTPStatus.INTERNAL_SERVER_ERROR
        )
    except Exception:
        logger.exception("Unexpected error in OAuth callback for %r", server_name)
        return JsonResponse({"error": "Unexpected error"}, status=HTTPStatus.INTERNAL_SERVER_ERROR)

    success_url = resolve_setting("AI_SDK_MCP_OAUTH_SUCCESS_URL", "/")
    if not url_has_allowed_host_and_scheme(success_url, allowed_hosts={request.get_host()}):
        success_url = "/"
    separator = "&" if "?" in success_url else "?"
    return HttpResponseRedirect(f"{success_url}{separator}connected={server_name}")
