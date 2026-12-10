from __future__ import annotations

from typing import TYPE_CHECKING

from pydantic import BaseModel

from django_ai_sdk.errors import UserError
from django_ai_sdk.integrations.registry import get_integrations
from django_ai_sdk.logger import get_logger

if TYPE_CHECKING:
    from django_ai_sdk.integrations.webhooks.base import InboundEvent

logger = get_logger(__name__)


class Recipient(BaseModel):
    integration: str
    conversation_id: str
    thread_ref: str = ""


class NotDelivered(UserError):
    pass


class MessengerIntegration:
    max_chunk_length: int = 3500

    def get_recipient(self, event: InboundEvent) -> Recipient:
        return Recipient(
            integration=event.integration,
            conversation_id=event.conversation_id,
            thread_ref=event.thread_ref,
        )

    async def send(self, to: Recipient, text: str) -> bool:
        """Format, split and post Markdown text; False when the platform did not take it."""
        logger.warning("%s does not implement send(); nothing was sent", type(self).__name__)
        return False

    async def ask(self, to: Recipient, text: str, choices: list[tuple[str, str]]) -> bool:
        return await self.send(to, text)


async def send(to: Recipient, text: str) -> None:
    """Send Markdown text through the integration ``to`` names; raises NotDelivered."""
    integration = (await get_integrations([to.integration])).get(to.integration)
    if not isinstance(integration, MessengerIntegration):
        raise NotDelivered(f"{to.integration!r} is not an integration that can send messages.")
    if not await integration.send(to, text):
        raise NotDelivered(f"{to.integration!r} did not accept the message.")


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
    "MessengerIntegration",
    "NotDelivered",
    "Recipient",
    "send",
    "split_text",
]
