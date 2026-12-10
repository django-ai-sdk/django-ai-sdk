from __future__ import annotations

import asyncio
from functools import partial
from typing import TYPE_CHECKING, Any, cast

import httpx2
from asgiref.sync import sync_to_async
from django.core.management.base import BaseCommand, CommandError
from django.db import close_old_connections
from django_tasks import DEFAULT_TASK_BACKEND_ALIAS, task_backends
from django_tasks.backends.immediate import ImmediateBackend
from tenacity import (
    AsyncRetrying,
    RetryCallState,
    retry_if_exception_type,
    retry_if_not_exception_type,
    wait_exponential,
)

from django_ai_sdk.integrations.messaging import ListenRefused, MessengerIntegration
from django_ai_sdk.integrations.registry import get_all_integrations
from django_ai_sdk.integrations.webhooks.base import WebhookIntegration
from django_ai_sdk.integrations.webhooks.inbound import queue_inbound, queue_press
from django_ai_sdk.logger import get_logger

if TYPE_CHECKING:
    from argparse import ArgumentParser

    from django_ai_sdk.integrations.messaging import ButtonPress
    from django_ai_sdk.integrations.webhooks.base import InboundEvent

logger = get_logger(__name__)

MAX_RETRY_SECONDS = 30


class Command(BaseCommand):
    help = (
        "Receive chat messages without a public URL: run listen() of every messaging "
        "integration, or of the names given."
    )

    def add_arguments(self, parser: ArgumentParser) -> None:
        parser.add_argument("names", nargs="*", help="Registry names; all listeners when empty.")
        parser.add_argument(
            "--replace-webhook",
            action="store_true",
            help="Remove a webhook that is set instead of refusing to listen.",
        )

    def handle(self, *args: Any, **options: Any) -> None:
        names = cast("list[str]", options["names"])
        replace_webhook = bool(options["replace_webhook"])
        asyncio.run(self.listen(names, replace_webhook=replace_webhook))

    async def listen(self, names: list[str], *, replace_webhook: bool) -> None:
        warn_if_tasks_run_inline()
        integrations = await get_listeners(names)
        if not integrations:
            raise CommandError("No messaging integration with listen() to run.")
        self.stdout.write(f"Listening on {', '.join(i.name for i in integrations)}")
        await listen_all(integrations, replace_webhook=replace_webhook)


def warn_if_tasks_run_inline() -> None:
    if isinstance(task_backends[DEFAULT_TASK_BACKEND_ALIAS], ImmediateBackend):
        logger.warning(
            "The default django-tasks backend is ImmediateBackend, so every message runs "
            "its agent inside ai_sdk_listen and blocks polling until it is done. "
            "Configure a queueing backend and run a task worker."
        )


async def get_listeners(names: list[str]) -> list[WebhookIntegration]:
    integrations = await get_all_integrations()
    unknown = [name for name in names if name not in integrations]
    if unknown:
        raise CommandError(f"Unknown integrations: {', '.join(unknown)}")
    return [
        integration
        for name, integration in integrations.items()
        if (not names or name in names)
        and isinstance(integration, WebhookIntegration)
        and isinstance(integration, MessengerIntegration)
    ]


async def listen_all(integrations: list[WebhookIntegration], *, replace_webhook: bool) -> None:
    async with asyncio.TaskGroup() as group:
        for integration in integrations:
            group.create_task(keep_listening(integration, replace_webhook=replace_webhook))


async def keep_listening(integration: WebhookIntegration, *, replace_webhook: bool) -> None:
    if not isinstance(integration, MessengerIntegration):
        raise CommandError(f"{integration.name!r} cannot listen: it does not send messages.")
    retrying = AsyncRetrying(
        wait=wait_exponential(multiplier=1, max=MAX_RETRY_SECONDS),
        retry=retry_if_exception_type(Exception) & retry_if_not_exception_type(ListenRefused),
        before_sleep=partial(log_listen_retry, integration.name),
        reraise=True,
    )
    try:
        async for attempt in retrying:
            with attempt:
                await close_stale_connections()
                await integration.listen(
                    partial(queue_listened_event, integration),
                    on_press=partial(queue_listened_press, integration),
                    replace_webhook=replace_webhook,
                )
    except ListenRefused as refusal:
        logger.error("Not listening on %r: %s", integration.name, refusal)


def log_listen_retry(name: str, retry_state: RetryCallState) -> None:
    error = retry_state.outcome.exception() if retry_state.outcome else None
    if isinstance(error, (httpx2.HTTPError, ConnectionError)):
        # Type only: the message can hold a URL with the bot token in it.
        logger.warning(
            "Listening on %r stopped (%s); retrying in %ss",
            name,
            type(error).__name__,
            retry_state.upcoming_sleep,
        )
        return
    logger.exception(
        "Listening on %r failed; retrying in %ss",
        name,
        retry_state.upcoming_sleep,
        exc_info=error,
    )


async def queue_listened_event(integration: WebhookIntegration, event: InboundEvent) -> bool:
    await close_stale_connections()
    return await queue_inbound(integration, event)


async def queue_listened_press(integration: WebhookIntegration, press: ButtonPress) -> bool:
    await close_stale_connections()
    return await queue_press(integration, press)


async def close_stale_connections() -> None:
    await sync_to_async(close_old_connections)()
