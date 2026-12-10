from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

import httpx2
from telegramify_markdown import MessageEntity, convert, split_entities

from django_ai_sdk.integrations.messaging import (
    ButtonPress,
    ListenRefused,
    MessengerIntegration,
    Recipient,
)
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
    from collections.abc import Awaitable, Callable

    from django.http import HttpRequest, HttpResponse

logger = get_logger(__name__)

API_BASE = "https://api.telegram.org"

# Telegram rejects a longer message.
MAX_MESSAGE_LENGTH = 4096

SECRET_HEADER = "X-Telegram-Bot-Api-Secret-Token"

POLL_SECONDS = 30

REFUSING_ERROR_CODES = frozenset({401, 404})

MENTION_PATTERN = re.compile(r"^@\w+\s*")


class TelegramIntegration(WebhookIntegration, MessengerIntegration):
    name = "telegram"
    label = "Telegram"
    max_chunk_length = MAX_MESSAGE_LENGTH
    can_send_buttons = True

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
        return self.parse_event_payload(update)

    def parse_event_payload(self, update: dict[str, Any]) -> InboundEvent | None:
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

    def parse_press(self, request: HttpRequest) -> ButtonPress | None:
        update = self.read_json_body(request)
        if update is None:
            return None
        return self.parse_press_payload(update)

    def parse_press_payload(self, update: dict[str, Any]) -> ButtonPress | None:
        callback = update.get("callback_query")
        if not isinstance(callback, dict) or not callback.get("id"):
            return None
        message = callback.get("message") or {}
        chat = message.get("chat") or {}
        return ButtonPress(
            integration=self.name,
            value=str(callback.get("data") or ""),
            press_id=str(callback["id"]),
            recipient=Recipient(integration=self.name, conversation_id=str(chat.get("id", ""))),
            message_ref=str(message.get("message_id", "")),
            external_user_id=str((callback.get("from") or {}).get("id", "")),
        )

    async def acknowledge_press(self, press: ButtonPress) -> None:
        await self.post_reply(
            self.get_api_url("answerCallbackQuery"), json={"callback_query_id": press.press_id}
        )

    async def listen(
        self,
        on_event: Callable[[InboundEvent], Awaitable[object]],
        *,
        on_press: Callable[[ButtonPress], Awaitable[object]] | None = None,
        replace_webhook: bool = False,
    ) -> None:
        """Long-poll getUpdates until cancelled; refuses while a webhook is set unless replace_webhook."""
        if not self.secret("BOT_TOKEN"):
            raise ListenRefused(f"Set AI_SDK_INTEGRATIONS[{self.name!r}]['BOT_TOKEN'].")
        async with httpx2.AsyncClient(timeout=POLL_SECONDS + 10) as client:
            info = await self.call_api(client, "getWebhookInfo", {})
            self.refuse_on_bad_token(info)
            if (info.get("result") or {}).get("url"):
                if not replace_webhook:
                    raise ListenRefused(
                        f"{self.name!r} has a webhook set, and Telegram delivers updates to "
                        "a webhook or to polling, not both. Remove it, or run "
                        "ai_sdk_listen --replace-webhook."
                    )
                await self.call_api(client, "deleteWebhook", {})
            offset = 0
            while True:
                body = await self.call_api(
                    client,
                    "getUpdates",
                    {
                        "offset": offset,
                        "timeout": POLL_SECONDS,
                        "allowed_updates": ["message", "callback_query"],
                    },
                )
                self.refuse_on_bad_token(body)
                if not body.get("ok"):
                    raise ConnectionError(f"getUpdates failed: {body.get('description')}")
                for update in body.get("result") or []:
                    offset = max(offset, int(update.get("update_id", 0)) + 1)
                    await self.dispatch_update(update, on_event, on_press)

    def refuse_on_bad_token(self, body: dict[str, Any]) -> None:
        if not body.get("ok") and body.get("error_code") in REFUSING_ERROR_CODES:
            raise ListenRefused(
                f"Telegram refused {self.name!r}'s BOT_TOKEN: {body.get('description')}"
            )

    async def dispatch_update(
        self,
        update: dict[str, Any],
        on_event: Callable[[InboundEvent], Awaitable[object]],
        on_press: Callable[[ButtonPress], Awaitable[object]] | None,
    ) -> None:
        if (press := self.parse_press_payload(update)) is not None:
            if on_press is not None:
                await on_press(press)
        elif (event := self.parse_event_payload(update)) is not None:
            await on_event(event)

    async def call_api(
        self, client: httpx2.AsyncClient, method: str, data: dict[str, Any]
    ) -> dict[str, Any]:
        return json_body(await client.post(self.get_api_url(method), json=data))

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
        await self.send(self.get_recipient(event), text)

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
