from __future__ import annotations

import asyncio
import uuid
from typing import TYPE_CHECKING, Any

from django.core.cache import cache
from django_tasks import task

from django_ai_sdk.common import ChatMessage
from django_ai_sdk.conversation.models import Thread
from django_ai_sdk.integrations.messaging import ButtonPress, MessengerIntegration, get_linked_user
from django_ai_sdk.integrations.registry import get_integrations
from django_ai_sdk.integrations.webhooks.base import (
    InboundEvent,
    WebhookIntegration,
    current_event,
)
from django_ai_sdk.integrations.webhooks.signals import button_pressed, event_received
from django_ai_sdk.logger import get_logger
from django_ai_sdk.memories.services import MemoryService
from django_ai_sdk.storage.services import thread_metadata
from django_ai_sdk.utils import resolve_setting

if TYPE_CHECKING:
    from django.contrib.auth.base_user import AbstractBaseUser

    from django_ai_sdk.agents.base import Agent
    from django_ai_sdk.storage.base import BaseStorageAdapter

logger = get_logger(__name__)

TIMEOUT_MESSAGE = "Sorry, that took too long. Try asking something smaller."
ERROR_MESSAGE = "Sorry, something went wrong answering that."

THREAD_NAMESPACE = uuid.UUID("6b1f3c2e-9a84-4d1f-b7e0-2c8a5d9f1e44")


@task(queue_name="default")
async def handle_inbound(payload: dict[str, Any]) -> None:
    await run_inbound(payload)


async def run_inbound(payload: dict[str, Any]) -> None:
    event = InboundEvent.model_validate(payload)
    integration = (await get_integrations([event.integration])).get(event.integration)
    if not isinstance(integration, WebhookIntegration):
        logger.warning(
            "Dropping event for %r, which no longer receives webhooks", event.integration
        )
        return
    if event.is_followup and not await is_answered_thread(event):
        return

    key = f"ai_sdk:webhook:{event.integration}:{event.event_id}"
    if event.event_id and not await cache.aadd(key, 1, integration.dedup_ttl):
        logger.info("Dropping a repeat of %r event %s", event.integration, event.event_id)
        return

    for receiver, outcome in await event_received.asend_robust(
        sender=type(integration), event=event
    ):
        if isinstance(outcome, Exception):
            logger.error(
                "event_received receiver %r failed on a %r event",
                receiver,
                event.integration,
                exc_info=outcome,
            )

    agent = integration.resolve_agent()
    if agent is None:
        logger.error(
            "AI_SDK_INTEGRATIONS[%r]['AGENT'] does not resolve to a registered agent; "
            "answering with the error message",
            event.integration,
        )
        await integration.reply(event, ERROR_MESSAGE)
        return

    linked_user = await get_linked_user(event)
    principal = linked_user or await integration.aget_principal()

    storage, thread_id, history = await load_conversation(
        agent, integration, event, principal, linked_user
    )
    user_message = ChatMessage(role="user", content=event.text)
    messages = [*history, user_message]

    timeout = resolve_setting("AI_SDK_WEBHOOK_TIMEOUT", 120)
    token = current_event.set(event)
    try:
        text = await asyncio.wait_for(
            agent.run(messages, tools=True, user=principal, thread_id=thread_id),
            timeout=timeout,
        )
    except TimeoutError:
        logger.warning(
            "Agent %r timed out after %s seconds on a %r event",
            agent.name,
            timeout,
            event.integration,
        )
        text = TIMEOUT_MESSAGE
    except Exception:
        logger.exception("Agent run for a %r event failed", event.integration)
        text = ERROR_MESSAGE
    finally:
        current_event.reset(token)

    reply_text = str(text) if text else ERROR_MESSAGE
    if storage is not None:
        await persist_turn(storage, user_message, reply_text)
    await integration.reply(event, reply_text)


@task(queue_name="default")
async def handle_press(payload: dict[str, Any]) -> None:
    await run_press(payload)


async def run_press(payload: dict[str, Any]) -> None:
    press = ButtonPress.model_validate(payload)
    integration = (await get_integrations([press.integration])).get(press.integration)
    if not isinstance(integration, WebhookIntegration) or not isinstance(
        integration, MessengerIntegration
    ):
        logger.warning("Dropping a press for %r, which no longer sends messages", press.integration)
        return

    key = f"ai_sdk:press:{press.integration}:{press.press_id}"
    if press.press_id and not await cache.aadd(key, 1, integration.dedup_ttl):
        logger.info("Dropping a repeat of %r press %s", press.integration, press.press_id)
        return

    for receiver, outcome in await button_pressed.asend_robust(
        sender=type(integration), press=press
    ):
        if isinstance(outcome, Exception):
            logger.error(
                "button_pressed receiver %r failed on a %r press",
                receiver,
                press.integration,
                exc_info=outcome,
            )
    await integration.acknowledge_press(press)


async def is_answered_thread(event: InboundEvent) -> bool:
    # ponytail: looks in the database threads; an agent on other storage gets no follow-ups.
    return await Thread.objects.filter(
        metadata__integration=event.integration,
        metadata__conversation_id=event.conversation_id,
        metadata__thread_ref=event.thread_ref,
    ).aexists()


def get_source(integration: Any) -> str:
    return integration.account.integration_type if integration.account else integration.name


async def load_conversation(
    agent: Agent,
    integration: WebhookIntegration,
    event: InboundEvent,
    principal: AbstractBaseUser | None,
    linked_user: AbstractBaseUser | None,
) -> tuple[BaseStorageAdapter | None, str | None, list[ChatMessage]]:
    scope = integration.thread_scope(event)
    is_direct = isinstance(integration, MessengerIntegration) and integration.is_direct_message(
        event
    )
    if scope and linked_user is not None and not is_direct:
        scope = f"{scope}:user:{linked_user.pk}"
    storage_class = agent.storage_adapter
    if not scope or storage_class is None:
        return None, None, []

    thread_id = str(uuid.uuid5(THREAD_NAMESPACE, scope))
    if await storage_class.get_thread(thread_id) is None:
        try:
            await storage_class.create_thread(
                title=f"{integration.label}: {event.conversation_id}",
                metadata={
                    **thread_metadata(agent.agent_id, agent, "webhook"),
                    "integration": event.integration,
                    "source": get_source(integration),
                    "conversation_id": event.conversation_id,
                    "thread_ref": event.thread_ref,
                    "external_user_id": event.external_user_id,
                    "webhook_scope": scope,
                },
                user=principal,
                thread_id=thread_id,
            )
        except Exception:
            if await storage_class.get_thread(thread_id) is None:
                raise
        else:
            await MemoryService.link_memories(agent.agent_id, thread_id, user=principal)

    storage = storage_class(thread_id)
    history = await storage.get_messages()
    if agent.max_history and len(history) > agent.max_history:
        history = history[-agent.max_history :]
    return storage, thread_id, history


async def persist_turn(
    storage: BaseStorageAdapter,
    user_message: ChatMessage,
    reply_text: str,
) -> None:
    try:
        if not user_message.id:
            user_message.id = str(uuid.uuid4())
        await storage.store_chat_message(user_message)
        await storage.store_chat_message(
            ChatMessage(role="assistant", content=reply_text, id=str(uuid.uuid4()))
        )
    except Exception:
        logger.exception("Failed to persist webhook turn on thread %s", storage.thread_id)


__all__ = [
    "ERROR_MESSAGE",
    "TIMEOUT_MESSAGE",
    "handle_inbound",
    "handle_press",
    "run_inbound",
    "run_press",
]
