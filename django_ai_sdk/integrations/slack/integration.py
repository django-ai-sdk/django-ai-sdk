from __future__ import annotations

import asyncio
import json
import re
from functools import partial
from typing import TYPE_CHECKING, Any

import aiohttp
from django.http import JsonResponse
from slack_sdk.errors import SlackApiError, SlackClientError
from slack_sdk.http_retry.builtin_async_handlers import (
    AsyncRateLimitErrorRetryHandler,
    async_default_handlers,
)
from slack_sdk.signature import SignatureVerifier
from slack_sdk.socket_mode.aiohttp import SocketModeClient
from slack_sdk.socket_mode.response import SocketModeResponse
from slack_sdk.web.async_client import AsyncWebClient

from django_ai_sdk.integrations.messaging import (
    ButtonPress,
    ListenRefused,
    MessengerIntegration,
    Recipient,
    split_text,
)
from django_ai_sdk.integrations.webhooks.base import (
    REPLY_TIMEOUT_SECONDS,
    InboundEvent,
    WebhookIntegration,
)
from django_ai_sdk.logger import get_logger

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from django.http import HttpRequest, HttpResponse
    from slack_sdk.socket_mode.async_client import AsyncBaseSocketModeClient
    from slack_sdk.socket_mode.request import SocketModeRequest

logger = get_logger(__name__)

TIMESTAMP_HEADER = "X-Slack-Request-Timestamp"
SIGNATURE_HEADER = "X-Slack-Signature"

MENTION_PATTERN = re.compile(r"<@[A-Z0-9]+>")

USER_ID = re.compile(r"^[UW][A-Z0-9]+$")

REFUSED_TOKEN_ERRORS = frozenset(
    {
        "account_inactive",
        "invalid_auth",
        "not_allowed_token_type",
        "not_authed",
        "token_expired",
        "token_revoked",
    }
)


class SlackIntegration(WebhookIntegration, MessengerIntegration):
    name = "slack"
    label = "Slack"
    max_chunk_length = 11000
    can_send_buttons = True
    # A top-level message uses its own ts, so its replies land in the same thread.
    thread_per_ref = True

    def missing_config(self) -> str | None:
        return self.missing_secrets(
            "BOT_TOKEN",
            "SIGNING_SECRET",
            hint="the bot token from the Slack app's Install page, the signing secret from "
            "its Basic Information page.",
        ) or self.missing_audience("Slack member ids (U…)")

    def verify(self, request: HttpRequest) -> bool:
        signing_secret = self.secret("SIGNING_SECRET")
        if not signing_secret.strip():
            return False
        return SignatureVerifier(signing_secret).is_valid(
            request.body,
            request.headers.get(TIMESTAMP_HEADER),
            request.headers.get(SIGNATURE_HEADER),
        )

    def parse(self, request: HttpRequest) -> InboundEvent | HttpResponse | None:
        body = self.read_json_body(request)
        if body is None:
            return None

        if body.get("type") == "url_verification":
            return JsonResponse({"challenge": body.get("challenge", "")})

        return self.parse_event_payload(body)

    def parse_event_payload(self, body: dict[str, Any]) -> InboundEvent | None:
        event = body.get("event") or {}
        is_followup = self.is_followup(event, get_bot_user_id(body))
        if not is_followup and not self.is_answerable(event):
            return None

        text = MENTION_PATTERN.sub("", event.get("text", "")).strip()
        return InboundEvent(
            integration=self.name,
            event_id=body.get("event_id", ""),
            text=text,
            conversation_id=event.get("channel", ""),
            thread_ref=event.get("thread_ts") or event.get("ts", ""),
            external_user_id=event.get("user", ""),
            workspace_id=body.get("team_id", ""),
            is_followup=is_followup,
        )

    def parse_press(self, request: HttpRequest) -> ButtonPress | None:
        try:
            payload = json.loads(request.POST.get("payload") or "")
        except ValueError:
            return None
        return self.parse_press_payload(payload) if isinstance(payload, dict) else None

    def parse_press_payload(self, payload: dict[str, Any]) -> ButtonPress | None:
        if payload.get("type") != "block_actions":
            return None
        actions = payload.get("actions") or [{}]
        action = actions[0] if isinstance(actions[0], dict) else {}
        container = payload.get("container") or {}
        message = payload.get("message") or {}
        channel = (payload.get("channel") or {}).get("id") or container.get("channel_id", "")
        return ButtonPress(
            integration=self.name,
            value=str(action.get("value") or ""),
            press_id=str(payload.get("trigger_id") or action.get("action_ts") or ""),
            recipient=Recipient(
                integration=self.name,
                conversation_id=str(channel),
                thread_ref=str(message.get("thread_ts") or ""),
            ),
            message_ref=str(container.get("message_ts") or message.get("ts") or ""),
            external_user_id=str((payload.get("user") or {}).get("id", "")),
            workspace_id=str((payload.get("team") or {}).get("id", "")),
        )

    async def listen(
        self,
        on_event: Callable[[InboundEvent], Awaitable[object]],
        *,
        on_press: Callable[[ButtonPress], Awaitable[object]] | None = None,
        replace_webhook: bool = False,
    ) -> None:
        app_token = self.secret("APP_TOKEN")
        if not app_token:
            raise ListenRefused(
                f"Set AI_SDK_INTEGRATIONS[{self.name!r}]['APP_TOKEN'] to an app-level token "
                "(xapp-…) with connections:write, and enable Socket Mode in the Slack app."
            )
        client = SocketModeClient(app_token=app_token, web_client=self.get_web_client())
        client.socket_mode_request_listeners.append(
            partial(self.receive_request, on_event, on_press)
        )
        try:
            try:
                client.wss_uri = await client.issue_new_wss_url()
            except SlackApiError as exc:
                error = exc.response.get("error")
                if error in REFUSED_TOKEN_ERRORS:
                    raise ListenRefused(f"Slack refused APP_TOKEN: {error}") from exc
                raise
            await client.connect()
            await asyncio.Event().wait()
        finally:
            await client.close()

    async def receive_request(
        self,
        on_event: Callable[[InboundEvent], Awaitable[object]],
        on_press: Callable[[ButtonPress], Awaitable[object]] | None,
        client: AsyncBaseSocketModeClient,
        request: SocketModeRequest,
    ) -> None:
        await client.send_socket_mode_response(SocketModeResponse(envelope_id=request.envelope_id))
        if request.type == "events_api":
            if (event := self.parse_event_payload(request.payload)) is not None:
                await on_event(event)
        elif request.type == "interactive" and on_press is not None:
            if (press := self.parse_press_payload(request.payload)) is not None:
                await on_press(press)

    @staticmethod
    def is_answerable(event: dict[str, Any]) -> bool:
        # bot_id: our own reply came back (would loop). subtype: an edit, join or file share.
        if event.get("bot_id") or event.get("subtype"):
            return False
        if event.get("type") == "app_mention":
            return True
        return event.get("type") == "message" and event.get("channel_type") == "im"

    @staticmethod
    def is_followup(event: dict[str, Any], bot_user_id: str) -> bool:
        """A reply in a channel thread that does not mention the bot (needs message.channels)."""
        thread_ts = event.get("thread_ts")
        return bool(
            bot_user_id
            and event.get("type") == "message"
            and event.get("channel_type") in {"channel", "group"}
            and thread_ts
            and thread_ts != event.get("ts")
            and not event.get("bot_id")
            and not event.get("subtype")
            # A mention also arrives as app_mention, which answers it.
            and f"<@{bot_user_id}>" not in event.get("text", "")
        )

    async def reply(self, event: InboundEvent, text: str) -> None:
        await self.send(self.get_recipient(event), text)

    def is_direct_message(self, event: InboundEvent) -> bool:
        return event.conversation_id.startswith("D")

    def format_reply(self, markdown: str) -> list[dict[str, Any]]:
        """The Block Kit blocks a reply's Markdown is sent as; [] sends the text field alone."""
        return [{"type": "markdown", "text": markdown}]

    async def send(self, to: Recipient, text: str) -> bool:
        """Format, split and post; a member id (U…) as conversation_id opens a direct message."""
        chunks = split_text(text, max_length=self.max_chunk_length)
        return await self.post_messages(to, self.get_messages(chunks))

    async def ask(self, to: Recipient, text: str, choices: list[tuple[str, str]]) -> bool:
        chunks = split_text(text, max_length=self.max_chunk_length)
        return await self.post_messages(to, self.get_messages(chunks, choices=choices))

    def get_messages(
        self, chunks: list[str], *, choices: list[tuple[str, str]] | None = None
    ) -> list[dict[str, Any]]:
        messages = []
        for index, chunk in enumerate(chunks):
            blocks = self.format_reply(chunk)
            if choices and index == len(chunks) - 1:
                blocks = [*blocks, get_buttons_block(choices)]
            messages.append({"text": chunk, "blocks": blocks or None})
        return messages

    def get_web_client(self, session: aiohttp.ClientSession | None = None) -> AsyncWebClient:
        return AsyncWebClient(
            token=self.secret("BOT_TOKEN"),
            session=session,
            retry_handlers=[*async_default_handlers(), AsyncRateLimitErrorRetryHandler()],
        )

    async def post_messages(self, to: Recipient, messages: list[dict[str, Any]]) -> bool:
        timeout = aiohttp.ClientTimeout(total=REPLY_TIMEOUT_SECONDS)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            client = self.get_web_client(session)
            try:
                channel = await self.get_channel_id(client, to.conversation_id)
                for message in messages:
                    await client.chat_postMessage(
                        channel=channel, thread_ts=to.thread_ref or None, **message
                    )
            except SlackApiError as exc:
                logger.error(
                    "Slack refused a message to %s: %s",
                    to.conversation_id,
                    exc.response.get("error"),
                )
                return False
            except (SlackClientError, aiohttp.ClientError, TimeoutError) as exc:
                logger.error("Slack could not be reached: %s", type(exc).__name__)
                return False
        return True

    async def get_channel_id(self, client: AsyncWebClient, conversation_id: str) -> str:
        if not USER_ID.match(conversation_id):
            return conversation_id
        response = await client.conversations_open(users=conversation_id)
        return str(response["channel"]["id"])


def get_bot_user_id(body: dict[str, Any]) -> str:
    """The app's own bot user, from the event's authorizations."""
    for authorization in body.get("authorizations") or []:
        if isinstance(authorization, dict) and authorization.get("is_bot"):
            return str(authorization.get("user_id") or "")
    return ""


def get_buttons_block(choices: list[tuple[str, str]]) -> dict[str, Any]:
    return {
        "type": "actions",
        "elements": [
            {
                "type": "button",
                "text": {"type": "plain_text", "text": label},
                "value": value,
                "action_id": value,
                **({"style": "primary"} if index == 0 else {}),
            }
            for index, (label, value) in enumerate(choices)
        ],
    }
