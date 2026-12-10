from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

from pydantic import BaseModel

from django_ai_sdk.errors import UserError
from django_ai_sdk.integrations.registry import get_integrations
from django_ai_sdk.logger import get_logger

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from django.contrib.auth.base_user import AbstractBaseUser
    from django.http import HttpRequest

    from django_ai_sdk.integrations.models import LinkedAccount
    from django_ai_sdk.integrations.webhooks.base import InboundEvent

logger = get_logger(__name__)


class Recipient(BaseModel):
    integration: str
    conversation_id: str
    thread_ref: str = ""


class ButtonPress(BaseModel):
    integration: str
    value: str
    press_id: str
    recipient: Recipient
    message_ref: str = ""
    external_user_id: str = ""
    workspace_id: str = ""


class NotDelivered(UserError):
    pass


class ListenRefused(UserError):
    """listen() cannot run as configured; retrying will not help."""


class MessengerIntegration:
    max_chunk_length: int = 3500

    can_send_buttons: ClassVar[bool] = False

    def get_recipient(self, event: InboundEvent) -> Recipient:
        return Recipient(
            integration=event.integration,
            conversation_id=event.conversation_id,
            thread_ref=event.thread_ref,
        )

    def is_direct_message(self, event: InboundEvent) -> bool:
        return bool(event.external_user_id) and event.conversation_id == event.external_user_id

    async def send(self, to: Recipient, text: str) -> bool:
        """Format, split and post Markdown text; False when the platform did not take it."""
        logger.warning("%s does not implement send(); nothing was sent", type(self).__name__)
        return False

    async def ask(self, to: Recipient, text: str, choices: list[tuple[str, str]]) -> bool:
        return await self.send(to, text)

    def parse_press(self, request: HttpRequest) -> ButtonPress | None:
        return None

    async def acknowledge_press(self, press: ButtonPress) -> None:
        """Tell the platform the press was handled. No-op by default."""

    async def listen(
        self,
        on_event: Callable[[InboundEvent], Awaitable[object]],
        *,
        on_press: Callable[[ButtonPress], Awaitable[object]] | None = None,
        replace_webhook: bool = False,
    ) -> None:
        """Receive messages without a webhook until cancelled; the default cannot."""
        raise ListenRefused(f"{type(self).__name__} has no way to listen without a webhook.")


async def send(to: Recipient, text: str) -> None:
    """Send Markdown text through the integration ``to`` names; raises NotDelivered."""
    integration = (await get_integrations([to.integration])).get(to.integration)
    if not isinstance(integration, MessengerIntegration):
        raise NotDelivered(f"{to.integration!r} is not an integration that can send messages.")
    if not await integration.send(to, text):
        raise NotDelivered(f"{to.integration!r} did not accept the message.")


async def send_to_user(user: AbstractBaseUser, text: str, *, via: str = "") -> Recipient:
    """Send to the user's newest linked account, or their account on ``via``; raises NotDelivered."""
    from django_ai_sdk.integrations.models import LinkedAccount

    links = LinkedAccount.objects.filter(user=user)
    if via:
        links = links.filter(integration_name=via)
    link = await links.afirst()
    if link is None:
        where = f" on {via!r}" if via else ""
        raise NotDelivered(f"No linked account{where} to send to.")
    recipient = link.get_recipient()
    await send(recipient, text)
    return recipient


async def link_account(
    user: AbstractBaseUser, event: InboundEvent, *, display_name: str = ""
) -> LinkedAccount:
    """Link the sender of event to user; a sender linked before moves to user."""
    from django_ai_sdk.integrations.models import LinkedAccount

    if not event.external_user_id:
        raise UserError("The event names no sender to link.")
    integration = (await get_integrations([event.integration])).get(event.integration)
    defaults: dict[str, object] = {"user": user}
    if isinstance(integration, MessengerIntegration) and integration.is_direct_message(event):
        defaults["conversation_id"] = event.conversation_id
    if display_name:
        defaults["display_name"] = display_name
    link, _ = await LinkedAccount.objects.aupdate_or_create(
        integration_name=event.integration,
        external_user_id=event.external_user_id,
        defaults=defaults,
    )
    return link


async def get_linked_user(event: InboundEvent) -> AbstractBaseUser | None:
    """The active user the sender of event is linked to, or None."""
    from django_ai_sdk.integrations.models import LinkedAccount

    if not event.external_user_id:
        return None
    link = (
        await LinkedAccount.objects.select_related("user")
        .filter(integration_name=event.integration, external_user_id=event.external_user_id)
        .afirst()
    )
    if link is None or not link.user.is_active:
        return None
    return link.user


def split_text(text: str, max_length: int) -> list[str]:
    chunks: list[str] = []
    rest = text.strip()
    while len(rest) > max_length:
        cut = rest.rfind("\n\n", 0, max_length)
        if cut < max_length // 2:
            cut = rest.rfind("\n", 0, max_length)
        if cut < max_length // 2:
            cut = rest.rfind(" ", 0, max_length)
        if cut <= 0:
            cut = max_length
        chunks.append(rest[:cut].rstrip())
        rest = rest[cut:].lstrip()
    if rest:
        chunks.append(rest)
    return chunks or [""]


__all__ = [
    "ButtonPress",
    "ListenRefused",
    "MessengerIntegration",
    "NotDelivered",
    "Recipient",
    "get_linked_user",
    "link_account",
    "send",
    "send_to_user",
    "split_text",
]
