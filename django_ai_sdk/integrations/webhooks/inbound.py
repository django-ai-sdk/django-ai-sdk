from __future__ import annotations

import time
from typing import TYPE_CHECKING

from django.core.cache import cache

from django_ai_sdk.integrations.webhooks.tasks import handle_inbound, handle_press
from django_ai_sdk.logger import get_logger
from django_ai_sdk.utils import resolve_setting

if TYPE_CHECKING:
    from django_ai_sdk.integrations.messaging import ButtonPress
    from django_ai_sdk.integrations.webhooks.base import InboundEvent, WebhookIntegration

logger = get_logger(__name__)


async def queue_inbound(integration: WebhookIntegration, event: InboundEvent) -> bool:
    name = integration.name
    if not event.text.strip():
        return False

    if not integration.allows(event):
        logger.info(
            "Ignoring a %r event from sender %r in workspace %r; add it to "
            "AI_SDK_INTEGRATIONS[%r]['ALLOW_FROM'] or ['ALLOW_WORKSPACES'] to answer it",
            name,
            event.external_user_id,
            event.workspace_id,
            name,
        )
        return False

    if await is_over_rate_limit(name, event):
        logger.info(
            "Ignoring a %r event from %r: over the rate limit",
            name,
            event.external_user_id,
        )
        return False

    max_text = resolve_setting("AI_SDK_WEBHOOK_MAX_TEXT", 4000)
    if len(event.text) > max_text:
        logger.info(
            "Truncated a %r event from %d to %d characters",
            name,
            len(event.text),
            max_text,
        )
    event.text = event.text[:max_text]

    await handle_inbound.aenqueue(event.model_dump())
    return True


async def queue_press(integration: WebhookIntegration, press: ButtonPress) -> bool:
    if not integration.allows_sender(press.external_user_id, press.workspace_id):
        logger.info(
            "Ignoring a %r button press from sender %r in workspace %r",
            integration.name,
            press.external_user_id,
            press.workspace_id,
        )
        return False
    await handle_press.aenqueue(press.model_dump())
    return True


async def is_over_rate_limit(name: str, event: InboundEvent) -> bool:
    per_minute = int(resolve_setting("AI_SDK_WEBHOOK_RATE_LIMIT_PER_MINUTE", 0) or 0)
    if per_minute <= 0:
        return False
    sender = event.external_user_id or "unknown"
    key = f"ai_sdk:webhook:rl:{name}:{sender}:{int(time.time() // 60)}"
    # Async calls: DatabaseCache may not run on the event loop.
    if await cache.aadd(key, 1, timeout=120):
        return False
    return await cache.aincr(key) > per_minute


__all__ = ["queue_inbound", "queue_press"]
