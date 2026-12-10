from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import aiohttp
import pytest
from django.test import override_settings
from django_ai_sdk.integrations.messaging import MessengerIntegration, Recipient
from django_ai_sdk.integrations.slack.integration import SlackIntegration
from slack_sdk.errors import SlackApiError
from slack_sdk.http_retry.builtin_async_handlers import AsyncRateLimitErrorRetryHandler
from slack_sdk.web.async_client import AsyncWebClient

CONFIG = {"slack": {"BOT_TOKEN": "xoxb-test", "SIGNING_SECRET": "s", "ALLOW_FROM": "*"}}
OK = {"ok": True}


def refusal(error):
    return SlackApiError("refused", {"ok": False, "error": error})


def posted(api):
    return [call.kwargs for call in api.post.await_args_list]


class TextSlack(SlackIntegration):
    def format_reply(self, markdown):
        return []


@pytest.fixture
def slack():
    with override_settings(AI_SDK_INTEGRATIONS=CONFIG):
        yield SlackIntegration()


@pytest.fixture
def api():
    opened = {"ok": True, "channel": {"id": "D9"}}
    with (
        patch.object(AsyncWebClient, "chat_postMessage", autospec=True, return_value=OK) as post,
        patch.object(
            AsyncWebClient, "conversations_open", autospec=True, return_value=opened
        ) as open_dm,
    ):
        yield SimpleNamespace(post=post, open_dm=open_dm)


class TestSend:
    def test_it_is_a_messenger(self, slack):
        assert isinstance(slack, MessengerIntegration)

    async def test_a_channel_gets_a_markdown_block_in_its_thread(self, slack, api):
        to = Recipient(integration="slack", conversation_id="C1", thread_ref="17.5")
        assert await slack.send(to, "**done**") is True
        assert posted(api) == [
            {
                "channel": "C1",
                "text": "**done**",
                "blocks": [{"type": "markdown", "text": "**done**"}],
                "thread_ts": "17.5",
            }
        ]
        assert api.post.await_args.args[0].token == "xoxb-test"
        api.open_dm.assert_not_awaited()

    async def test_a_member_id_opens_a_direct_message_first(self, slack, api):
        to = Recipient(integration="slack", conversation_id="U024BE7LH")
        assert await slack.send(to, "hi") is True
        assert api.open_dm.await_args.kwargs == {"users": "U024BE7LH"}
        assert posted(api) == [
            {
                "channel": "D9",
                "text": "hi",
                "blocks": [{"type": "markdown", "text": "hi"}],
                "thread_ts": None,
            }
        ]

    async def test_a_direct_message_slack_will_not_open_is_a_failure(self, slack, api, caplog):
        api.open_dm.side_effect = refusal("user_not_found")
        to = Recipient(integration="slack", conversation_id="U024BE7LH")
        assert await slack.send(to, "hi") is False
        assert "user_not_found" in caplog.text
        api.post.assert_not_awaited()

    async def test_long_text_is_split_into_messages(self, slack, api):
        to = Recipient(integration="slack", conversation_id="C1")
        assert await slack.send(to, "a" * 8000 + "\n\n" + "b" * 8000) is True
        assert [body["text"] for body in posted(api)] == ["a" * 8000, "b" * 8000]
        assert all(len(body["blocks"][0]["text"]) <= 12000 for body in posted(api))

    async def test_one_send_opens_one_connection(self, slack, api):
        to = Recipient(integration="slack", conversation_id="U024BE7LH")
        assert await slack.send(to, "a" * 8000 + "\n\n" + "b" * 8000) is True
        clients = [
            call.args[0] for call in [*api.open_dm.await_args_list, *api.post.await_args_list]
        ]
        assert len(clients) == 3
        assert len({id(client.session) for client in clients}) == 1
        assert clients[0].session is not None

    async def test_slack_retries_after_a_rate_limit(self, slack, api):
        await slack.send(Recipient(integration="slack", conversation_id="C1"), "hi")
        handlers = api.post.await_args.args[0].retry_handlers
        assert any(isinstance(h, AsyncRateLimitErrorRetryHandler) for h in handlers)

    async def test_a_refusal_stops_and_is_logged(self, slack, api, caplog):
        api.post.side_effect = refusal("channel_not_found")
        to = Recipient(integration="slack", conversation_id="C1")
        assert await slack.send(to, "a" * 8000 + "\n\n" + "b" * 8000) is False
        assert "channel_not_found" in caplog.text
        assert api.post.await_count == 1

    async def test_an_unreachable_api_is_a_failure(self, slack, api, caplog):
        api.post.side_effect = aiohttp.ClientConnectionError("xoxb-test")
        to = Recipient(integration="slack", conversation_id="C1")
        assert await slack.send(to, "hi") is False
        assert "ClientConnectionError" in caplog.text
        assert "xoxb-test" not in caplog.text

    async def test_no_blocks_sends_the_text_field_alone(self, api):
        to = Recipient(integration="slack", conversation_id="C1")
        with override_settings(AI_SDK_INTEGRATIONS=CONFIG):
            await TextSlack().send(to, "**done**")
        assert posted(api)[0] == {
            "channel": "C1",
            "text": "**done**",
            "blocks": None,
            "thread_ts": None,
        }


class TestAsk:
    async def test_choices_become_buttons_under_the_text(self, slack, api):
        to = Recipient(integration="slack", conversation_id="C1")
        assert await slack.ask(to, "**Deploy?**", [("Yes", "y"), ("No", "n")]) is True
        message = posted(api)[0]
        assert message["text"] == "**Deploy?**"
        markdown, actions = message["blocks"]
        assert markdown == {"type": "markdown", "text": "**Deploy?**"}
        assert [(b["text"]["text"], b["value"]) for b in actions["elements"]] == [
            ("Yes", "y"),
            ("No", "n"),
        ]
        assert actions["elements"][0]["style"] == "primary"

    async def test_one_ask_opens_one_connection(self, slack, api):
        to = Recipient(integration="slack", conversation_id="C1")
        await slack.ask(to, "a" * 8000 + "\n\n" + "b" * 8000, [("Yes", "y")])
        sessions = {id(call.args[0].session) for call in api.post.await_args_list}
        assert api.post.await_count == 2
        assert len(sessions) == 1

    async def test_only_the_last_message_carries_the_buttons(self, slack, api):
        to = Recipient(integration="slack", conversation_id="C1")
        await slack.ask(to, "a" * 8000 + "\n\n" + "b" * 8000, [("Yes", "y")])
        first, second = posted(api)
        assert [block["type"] for block in first["blocks"]] == ["markdown"]
        assert [block["type"] for block in second["blocks"]] == ["markdown", "actions"]
