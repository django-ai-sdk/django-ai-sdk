from __future__ import annotations

from typing import TYPE_CHECKING

from django.http import HttpResponse, HttpResponseNotFound
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_http_methods

from django_ai_sdk.integrations.messaging import MessengerIntegration
from django_ai_sdk.integrations.registry import get_integrations
from django_ai_sdk.integrations.webhooks.base import WebhookIntegration
from django_ai_sdk.integrations.webhooks.inbound import queue_inbound, queue_press
from django_ai_sdk.logger import get_logger

if TYPE_CHECKING:
    from django.http import HttpRequest

logger = get_logger(__name__)

warned_unconfigured_names: set[str] = set()


@csrf_exempt
async def receive(request: HttpRequest, name: str) -> HttpResponse:
    integration = await get_receiving_integration(request, name)
    if integration is None:
        return HttpResponseNotFound()

    if not integration.verify(request):
        return HttpResponse(status=401)

    if isinstance(integration, MessengerIntegration):
        press = integration.parse_press(request)
        if press is not None:
            await queue_press(integration, press)
            return HttpResponse(status=200)

    parsed = integration.parse(request)

    if isinstance(parsed, HttpResponse):
        return parsed

    if parsed is None or not await queue_inbound(integration, parsed):
        return HttpResponse(status=200)
    return integration.ack(parsed)


@csrf_exempt
@require_http_methods(["POST"])
async def receive_press(request: HttpRequest, name: str) -> HttpResponse:
    integration = await get_receiving_integration(request, name)
    if not isinstance(integration, MessengerIntegration) or not integration.can_send_buttons:
        return HttpResponseNotFound()

    if not integration.verify(request):
        return HttpResponse(status=401)

    press = integration.parse_press(request)
    if press is not None:
        await queue_press(integration, press)
    return HttpResponse(status=200)


async def get_receiving_integration(request: HttpRequest, name: str) -> WebhookIntegration | None:
    if request.method != "POST":
        return None
    integration = (await get_integrations([name])).get(name)
    if not isinstance(integration, WebhookIntegration):
        return None
    if integration.detail:
        if name not in warned_unconfigured_names:
            warned_unconfigured_names.add(name)
            logger.warning("Refusing webhooks for %r: %s", name, integration.detail)
        return None
    return integration


__all__ = ["receive", "receive_press"]
