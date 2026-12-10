from __future__ import annotations

from unittest.mock import AsyncMock, Mock, patch

import httpx2
import pytest
from django.test import override_settings
from django.core.exceptions import ImproperlyConfigured
from django_ai_sdk.integrations.messaging import MessengerIntegration, Recipient
from django_ai_sdk.integrations.telegram.apps import TelegramConfig
from django_ai_sdk.integrations.telegram.integration import TelegramIntegration
from django_ai_sdk.integrations.webhooks.base import InboundEvent

CONFIG = {"telegram": {"BOT_TOKEN": "12345:AAtest", "WEBHOOK_SECRET": "s", "ALLOW_FROM": "*"}}
TO = Recipient(integration="telegram", conversation_id="848151", thread_ref="11")
OK = {"ok": True}
BLOCKED = {"ok": False, "description": "Forbidden: bot was blocked"}


def fake_responses(*bodies):
    return AsyncMock(side_effect=[Mock(json=Mock(return_value=body)) for body in bodies])


def posted_payloads(post):
    return [call.kwargs["json"] for call in post.await_args_list]


def count_clients():
    opened = []
    enter = httpx2.AsyncClient.__aenter__

    async def counting_enter(client):
        opened.append(client)
        return await enter(client)

    return opened, patch.object(httpx2.AsyncClient, "__aenter__", counting_enter)


class RawTelegram(TelegramIntegration):
    def format_reply(self, markdown):
        return markdown, []


@pytest.fixture
def telegram():
    with override_settings(AI_SDK_INTEGRATIONS=CONFIG):
        yield TelegramIntegration()


class TestSend:
    def test_it_is_a_messenger(self, telegram):
        assert isinstance(telegram, MessengerIntegration)

    async def test_a_recipient_gets_text_and_entities_in_reply_to_its_message(self, telegram):
        post = fake_responses(OK)
        with patch("httpx2.AsyncClient.post", post):
            assert await telegram.send(TO, "**Deploy done.**") is True
        assert post.await_args.args[0].endswith("/bot12345:AAtest/sendMessage")
        assert posted_payloads(post) == [
            {
                "chat_id": "848151",
                "reply_parameters": {"message_id": 11},
                "text": "Deploy done.",
                "entities": [{"type": "bold", "offset": 0, "length": 12}],
            }
        ]

    async def test_a_link_becomes_a_text_link_entity(self, telegram):
        post = fake_responses(OK)
        with patch("httpx2.AsyncClient.post", post):
            await telegram.send(TO, "[docs](https://x.io/?a=1&b=2)")
        payload = posted_payloads(post)[0]
        assert payload["text"] == "docs"
        assert payload["entities"] == [
            {"type": "text_link", "offset": 0, "length": 4, "url": "https://x.io/?a=1&b=2"}
        ]
        assert "parse_mode" not in payload

    async def test_long_text_is_split_and_only_the_first_part_replies(self, telegram):
        post = fake_responses(OK, OK)
        text = "a" * 3000 + "\n\n" + "**" + "b" * 3000 + "**"
        with patch("httpx2.AsyncClient.post", post):
            assert await telegram.send(TO, text) is True
        first, second = posted_payloads(post)
        assert first["text"].strip() == "a" * 3000
        assert "reply_parameters" in first
        assert second["text"] == "b" * 3000
        assert second["entities"] == [{"type": "bold", "offset": 0, "length": 3000}]
        assert "reply_parameters" not in second

    async def test_every_part_fits_in_a_telegram_message(self, telegram):
        post = fake_responses(*[OK] * 5)
        with patch("httpx2.AsyncClient.post", post):
            assert await telegram.send(TO, "word " * 3000) is True
        assert all(len(payload["text"]) <= 4096 for payload in posted_payloads(post))

    async def test_one_send_opens_one_connection(self, telegram):
        post = fake_responses(OK, OK)
        opened, counting = count_clients()
        with patch("httpx2.AsyncClient.post", post), counting:
            assert await telegram.send(TO, "a" * 3000 + "\n\n" + "b" * 3000) is True
        assert post.await_count == 2
        assert len(opened) == 1

    async def test_reply_to_with_a_recipient_is_refused(self, telegram):
        with pytest.raises(TypeError):
            await telegram.send(TO, "hi", reply_to="11")

    async def test_a_refusal_is_a_failure(self, telegram, caplog):
        post = fake_responses(BLOCKED)
        with patch("httpx2.AsyncClient.post", post):
            assert await telegram.send(TO, "hi") is False
        assert post.await_count == 1
        assert "bot was blocked" in caplog.text

    async def test_a_chat_id_string_keeps_the_raw_text_behaviour(self, telegram):
        post = fake_responses(OK)
        with patch("httpx2.AsyncClient.post", post):
            assert await telegram.send("848151", "**raw**" + "x" * 5000, reply_to="11") is True
        payload = posted_payloads(post)[0]
        assert payload["text"].startswith("**raw**")
        assert len(payload["text"]) == 4096
        assert "entities" not in payload
        assert "parse_mode" not in payload
        assert payload["reply_parameters"] == {"message_id": 11}

    async def test_an_overridden_format_reply_sends_raw_markdown(self):
        post = fake_responses(OK)
        with override_settings(AI_SDK_INTEGRATIONS=CONFIG), patch("httpx2.AsyncClient.post", post):
            assert await RawTelegram().send(TO, "**hi**") is True
        payload = posted_payloads(post)[0]
        assert payload["text"] == "**hi**"
        assert payload["entities"] == []


class TestApp:
    def test_without_telegramify_the_app_is_misconfigured(self):
        config = TelegramConfig.create("django_ai_sdk.integrations.telegram")
        with (
            patch("django_ai_sdk.integrations.telegram.apps.find_spec", return_value=None),
            pytest.raises(ImproperlyConfigured, match=r"django-ai-sdk\[telegram\]"),
        ):
            config.ready()


class TestAsk:
    async def test_choices_become_an_inline_keyboard(self, telegram):
        post = fake_responses(OK)
        with patch("httpx2.AsyncClient.post", post):
            assert await telegram.ask(TO, "Deploy?", [("Yes", "y"), ("No", "n")]) is True
        assert posted_payloads(post)[0]["reply_markup"] == {
            "inline_keyboard": [
                [{"text": "Yes", "callback_data": "y"}, {"text": "No", "callback_data": "n"}]
            ]
        }

    async def test_one_ask_opens_one_connection(self, telegram):
        post = fake_responses(OK, OK)
        opened, counting = count_clients()
        with patch("httpx2.AsyncClient.post", post), counting:
            await telegram.ask(TO, "a" * 3000 + "\n\n" + "b" * 3000, [("Yes", "y")])
        assert len(opened) == 1

    async def test_only_the_last_part_carries_the_keyboard(self, telegram):
        post = fake_responses(OK, OK)
        with patch("httpx2.AsyncClient.post", post):
            await telegram.ask(TO, "a" * 3000 + "\n\n" + "b" * 3000, [("Yes", "y")])
        first, second = posted_payloads(post)
        assert "reply_markup" not in first
        assert "reply_markup" in second


class TestGetRecipient:
    def test_a_reply_goes_to_the_chat_under_the_question(self, telegram):
        event = InboundEvent(
            integration="telegram",
            event_id="1",
            text="hi",
            conversation_id="848151",
            thread_ref="11",
        )
        assert telegram.get_recipient(event) == TO
