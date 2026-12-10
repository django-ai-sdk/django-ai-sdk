from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

import httpx2
from telegramify_markdown import MessageEntity, convert, split_entities

from django_ai_sdk.integrations.messaging import MessengerIntegration, Recipient
from django_ai_sdk.integrations.telegram.verify import is_sent_by_telegram
from django_ai_sdk.integrations.webhooks.base import (
    REPLY_TIMEOUT_SECONDS,
    UNSIGNED_DEDUP_TTL,
    InboundEvent,
    WebhookIntegration,
    json_body,
)
from django_ai_sdk.logger import get_logger

if TYPE_CHECKING:
    from django.http import HttpRequest, HttpResponse

logger = get_logger(__name__)

API_BASE = "https://api.telegram.org"

# Telegram rejects a longer message.
MAX_MESSAGE_LENGTH = 4096

SECRET_HEADER = "X-Telegram-Bot-Api-Secret-Token"

MENTION_PATTERN = re.compile(r"^@\w+\s*")


class TelegramIntegration(WebhookIntegration, MessengerIntegration):
    name = "telegram"
    label = "Telegram"
    max_chunk_length = MAX_MESSAGE_LENGTH

    dedup_ttl = UNSIGNED_DEDUP_TTL

    def missing_config(self) -> str | None:
        # Anyone who knows the bot's name can message it.
        return self.missing_secrets(
            "BOT_TOKEN",
            "WEBHOOK_SECRET",
            hint="the bot token comes from @BotFather, the webhook secret is a value you "
            "choose and pass to setWebhook as secret_token.",
        ) or self.missing_audience("Telegram user ids")

    def verify(self, request: HttpRequest) -> bool:
        return is_sent_by_telegram(
            self.secret("WEBHOOK_SECRET"), request.headers.get(SECRET_HEADER, "")
        )

    def parse(self, request: HttpRequest) -> InboundEvent | HttpResponse | None:
        update = self.read_json_body(request)
        if update is None:
            return None

        # Only new messages; edits, channel posts and callbacks use other keys.
        message = update.get("message") or {}
        if not self.is_answerable(message):
            return None

        chat = message.get("chat") or {}
        sender = message.get("from") or {}
        return InboundEvent(
            integration=self.name,
            event_id=str(update.get("update_id", "")),
            text=MENTION_PATTERN.sub("", message.get("text", "")).strip(),
            conversation_id=str(chat.get("id", "")),
            # Reply to the message itself, so it lands in the right forum topic.
            thread_ref=str(message.get("message_id", "")),
            external_user_id=str(sender.get("id", "")),
        )

    @staticmethod
    def is_answerable(message: dict[str, Any]) -> bool:
        if (message.get("from") or {}).get("is_bot"):
            return False
        return bool(message.get("text"))

    def format_reply(self, markdown: str) -> tuple[str, list[MessageEntity]]:
        """The text and entities a reply's Markdown is sent as; override to send it otherwise."""
        return convert(markdown)

    def get_api_url(self, method: str) -> str:
        return f"{API_BASE}/bot{self.secret('BOT_TOKEN')}/{method}"

    async def send(self, to: Recipient | str, text: str, *, reply_to: str | None = None) -> bool:
        """A Recipient gets formatted, split Markdown; a chat id string gets raw text, cut to fit."""
        if isinstance(to, str):
            payload = {
                "chat_id": to,
                "text": text[:MAX_MESSAGE_LENGTH],
                **reply_parameters(reply_to),
            }
            async with httpx2.AsyncClient(timeout=REPLY_TIMEOUT_SECONDS) as client:
                return await self.post_message(client, payload)
        if reply_to is not None:
            raise TypeError("Pass the message to reply to as the Recipient's thread_ref.")
        async with httpx2.AsyncClient(timeout=REPLY_TIMEOUT_SECONDS) as client:
            return await self.send_markdown(client, to, text)

    async def ask(self, to: Recipient, text: str, choices: list[tuple[str, str]]) -> bool:
        keyboard = {
            "reply_markup": {
                "inline_keyboard": [
                    [{"text": label, "callback_data": value} for label, value in choices]
                ]
            }
        }
        async with httpx2.AsyncClient(timeout=REPLY_TIMEOUT_SECONDS) as client:
            return await self.send_markdown(client, to, text, last=keyboard)

    async def reply(self, event: InboundEvent, text: str) -> None:
        await self.send(event.conversation_id, text, reply_to=event.thread_ref or None)

    async def send_markdown(
        self,
        client: httpx2.AsyncClient,
        to: Recipient,
        markdown: str,
        *,
        last: dict[str, Any] | None = None,
    ) -> bool:
        chunks = split_entities(*self.format_reply(markdown), self.max_chunk_length)
        reply_to: str | None = to.thread_ref
        for index, (text, entities) in enumerate(chunks):
            extra = last if last and index == len(chunks) - 1 else {}
            payload = {
                "chat_id": to.conversation_id,
                "text": text,
                "entities": [entity.to_dict() for entity in entities],
                **reply_parameters(reply_to),
                **extra,
            }
            if not await self.post_message(client, payload):
                return False
            reply_to = None
        return True

    async def post_message(self, client: httpx2.AsyncClient, payload: dict[str, Any]) -> bool:
        response = await self.post_reply(
            self.get_api_url("sendMessage"), json=payload, client=client
        )
        if response is None:
            return False
        body = json_body(response)
        if not body.get("ok"):
            logger.error(
                "Telegram refused a send to %s: %s",
                payload.get("chat_id"),
                body.get("description", response.status_code),
            )
        return bool(body.get("ok"))


def reply_parameters(reply_to: str | None) -> dict[str, Any]:
    if reply_to and str(reply_to).isdigit():
        return {"reply_parameters": {"message_id": int(reply_to)}}
    return {}
