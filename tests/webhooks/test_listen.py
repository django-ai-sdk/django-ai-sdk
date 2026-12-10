from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import time
from unittest.mock import AsyncMock, Mock, patch
from urllib.parse import urlencode

import httpx2
import pytest
from django.core.cache import cache
from django.core.management import CommandError, call_command
from django.test import override_settings
from django.urls import resolve, reverse
from django_ai_sdk.integrations.messaging import (
    ButtonPress,
    ListenRefused,
    MessengerIntegration,
    Recipient,
)
from django_ai_sdk.integrations.registry import register, reset_registry
from django_ai_sdk.integrations.slack.integration import SlackIntegration
from django_ai_sdk.integrations.telegram.integration import TelegramIntegration
from django_ai_sdk.integrations.webhooks.base import InboundEvent
from django_ai_sdk.integrations.webhooks.signals import button_pressed
from django_ai_sdk.integrations.webhooks.tasks import run_press
from django_ai_sdk.integrations.webhooks.inbound import queue_inbound
from django_ai_sdk.integrations.webhooks.views import receive, receive_press
from django_ai_sdk.management.commands.ai_sdk_listen import (
    get_listeners,
    keep_listening,
    queue_listened_event,
    queue_listened_press,
    warn_if_tasks_run_inline,
)

from slack_sdk.errors import SlackApiError
from slack_sdk.socket_mode.request import SocketModeRequest

from tests.webhooks.test_webhook import DemoWebhookIntegration

SLACK_SECRET = "8f742231b10e8888abcd99yyyzzz85a5"
CONFIG = {
    "telegram": {
        "BOT_TOKEN": "12345:AAtest",
        "WEBHOOK_SECRET": "tg-secret",
        "ALLOW_FROM": ["848151"],
        "AGENT": "a.b.C",
    },
    "slack": {
        "BOT_TOKEN": "xoxb-test",
        "APP_TOKEN": "xapp-test",
        "SIGNING_SECRET": SLACK_SECRET,
        "ALLOW_FROM": ["U1"],
        "AGENT": "a.b.C",
    },
}


class Stop(Exception):
    pass


@pytest.fixture(autouse=True)
def registered_messengers():
    reset_registry()
    cache.clear()
    register(TelegramIntegration())
    register(SlackIntegration())
    with override_settings(AI_SDK_INTEGRATIONS=CONFIG, ALLOWED_HOSTS=["*"]):
        yield
    reset_registry()
    cache.clear()


@pytest.fixture
def enqueued():
    inbound = Mock(aenqueue=AsyncMock())
    press = Mock(aenqueue=AsyncMock())
    with (
        patch("django_ai_sdk.integrations.webhooks.inbound.handle_inbound", inbound),
        patch("django_ai_sdk.integrations.webhooks.inbound.handle_press", press),
    ):
        yield Mock(inbound=inbound.aenqueue, press=press.aenqueue)


def callback_update(sender=848151, data="confirmation:7:1"):
    return {
        "update_id": 40,
        "callback_query": {
            "id": "cb-1",
            "from": {"id": sender},
            "data": data,
            "message": {"message_id": 90, "chat": {"id": 848151}},
        },
    }


def message_update(update_id=41, text="hello"):
    return {
        "update_id": update_id,
        "message": {
            "message_id": 12,
            "from": {"id": 848151, "is_bot": False},
            "chat": {"id": 848151},
            "text": text,
        },
    }


def telegram_post(rf, update, secret="tg-secret"):
    return rf.post(
        "/api/integrations/telegram/webhook/",
        data=json.dumps(update).encode(),
        content_type="application/json",
        HTTP_X_TELEGRAM_BOT_API_SECRET_TOKEN=secret,
    )


def block_actions(user="U1"):
    return {
        "type": "block_actions",
        "trigger_id": "tr-1",
        "user": {"id": user},
        "team": {"id": "T1"},
        "channel": {"id": "C1"},
        "container": {"channel_id": "C1", "message_ts": "17.1"},
        "message": {"ts": "17.1", "thread_ts": "16.0"},
        "actions": [{"value": "confirmation:7:1", "action_ts": "17.2"}],
    }


def slack_interaction(rf, payload, *, sign=True):
    body = urlencode({"payload": json.dumps(payload)}).encode()
    timestamp = str(int(time.time()))
    digest = hmac.new(
        SLACK_SECRET.encode(), b"v0:%s:%s" % (timestamp.encode(), body), hashlib.sha256
    ).hexdigest()
    headers = (
        {"HTTP_X_SLACK_REQUEST_TIMESTAMP": timestamp, "HTTP_X_SLACK_SIGNATURE": f"v0={digest}"}
        if sign
        else {}
    )
    return rf.post(
        "/api/integrations/slack/interaction/",
        data=body,
        content_type="application/x-www-form-urlencoded",
        **headers,
    )


def api_response(body):
    return Mock(json=Mock(return_value=body))


def build_press(press_id="cb-1"):
    return ButtonPress(
        integration="telegram",
        value="confirmation:7:1",
        press_id=press_id,
        recipient=Recipient(integration="telegram", conversation_id="848151"),
        external_user_id="848151",
    )


class TestQueueInbound:
    def build_event(self, text="hello", sender="848151"):
        return InboundEvent(
            integration="telegram",
            event_id="1",
            text=text,
            conversation_id="848151",
            external_user_id=sender,
        )

    async def test_an_admitted_event_is_queued(self, enqueued):
        assert await queue_inbound(TelegramIntegration(), self.build_event()) is True
        assert enqueued.inbound.await_args.args[0]["text"] == "hello"

    async def test_an_unlisted_sender_is_dropped(self, enqueued):
        assert await queue_inbound(TelegramIntegration(), self.build_event(sender="9")) is False
        enqueued.inbound.assert_not_awaited()

    async def test_an_event_without_text_is_dropped(self, enqueued):
        assert await queue_inbound(TelegramIntegration(), self.build_event(text="  ")) is False

    async def test_a_long_question_is_cut(self, enqueued):
        with override_settings(AI_SDK_WEBHOOK_MAX_TEXT=5):
            await queue_inbound(TelegramIntegration(), self.build_event(text="abcdefgh"))
        assert enqueued.inbound.await_args.args[0]["text"] == "abcde"


class TestTelegramPressOnTheWebhook:
    async def test_a_press_is_queued(self, rf, enqueued):
        response = await receive(telegram_post(rf, callback_update()), "telegram")
        assert response.status_code == 200
        press = ButtonPress.model_validate(enqueued.press.await_args.args[0])
        assert press == ButtonPress(
            integration="telegram",
            value="confirmation:7:1",
            press_id="cb-1",
            recipient=Recipient(integration="telegram", conversation_id="848151"),
            message_ref="90",
            external_user_id="848151",
        )
        enqueued.inbound.assert_not_awaited()

    async def test_a_press_by_an_unlisted_sender_is_dropped(self, rf, enqueued):
        response = await receive(telegram_post(rf, callback_update(sender=9)), "telegram")
        assert response.status_code == 200
        enqueued.press.assert_not_awaited()

    async def test_a_press_with_a_wrong_secret_is_unauthorized(self, rf, enqueued):
        response = await receive(telegram_post(rf, callback_update(), secret="guess"), "telegram")
        assert response.status_code == 401
        enqueued.press.assert_not_awaited()

    async def test_a_message_is_still_an_event(self, rf, enqueued):
        await receive(telegram_post(rf, message_update()), "telegram")
        enqueued.inbound.assert_awaited_once()
        enqueued.press.assert_not_awaited()


class TestInteractionEndpoint:
    def test_the_path_is_named_and_routable(self):
        url = reverse("integrations_webhooks:interaction", args=["slack"])
        assert url == "/api/integrations/slack/interaction/"
        assert resolve(url).func.__name__ == "receive_press"

    async def test_a_signed_press_is_queued(self, rf, enqueued):
        response = await receive_press(slack_interaction(rf, block_actions()), "slack")
        assert response.status_code == 200
        press = ButtonPress.model_validate(enqueued.press.await_args.args[0])
        assert press.value == "confirmation:7:1"
        assert press.press_id == "tr-1"
        assert press.recipient == Recipient(
            integration="slack", conversation_id="C1", thread_ref="16.0"
        )
        assert press.message_ref == "17.1"
        assert (press.external_user_id, press.workspace_id) == ("U1", "T1")

    async def test_a_bad_signature_is_unauthorized(self, rf, enqueued):
        response = await receive_press(
            slack_interaction(rf, block_actions(), sign=False), "slack"
        )
        assert response.status_code == 401

    async def test_an_unlisted_sender_is_acknowledged_and_dropped(self, rf, enqueued):
        response = await receive_press(slack_interaction(rf, block_actions("U9")), "slack")
        assert response.status_code == 200
        enqueued.press.assert_not_awaited()

    async def test_another_payload_is_acknowledged_and_dropped(self, rf, enqueued):
        response = await receive_press(slack_interaction(rf, {"type": "view_submission"}), "slack")
        assert response.status_code == 200
        enqueued.press.assert_not_awaited()

    async def test_an_unknown_name_is_not_found(self, rf):
        response = await receive_press(slack_interaction(rf, block_actions()), "nope")
        assert response.status_code == 404

    async def test_an_integration_without_buttons_is_not_found(self, rf):
        register(DemoWebhookIntegration())
        response = await receive_press(slack_interaction(rf, block_actions()), "demo")
        assert response.status_code == 404

    async def test_a_get_is_not_allowed(self, rf):
        response = await receive_press(rf.get("/api/integrations/slack/interaction/"), "slack")
        assert response.status_code == 405

    def test_the_shipped_messengers_send_buttons(self):
        assert TelegramIntegration.can_send_buttons
        assert SlackIntegration.can_send_buttons
        assert not MessengerIntegration.can_send_buttons


class TestRunPress:
    async def test_receivers_get_the_press_and_telegram_hears_back(self):
        seen = []

        async def receiver(sender, press, **kwargs):
            seen.append(press)

        button_pressed.connect(receiver, dispatch_uid="test_press_receiver")
        post = AsyncMock(return_value=api_response({"ok": True}))
        try:
            with patch("httpx2.AsyncClient.post", post):
                await run_press(build_press().model_dump())
        finally:
            button_pressed.disconnect(dispatch_uid="test_press_receiver")
        assert seen == [build_press()]
        assert post.await_args.args[0].endswith("/answerCallbackQuery")
        assert post.await_args.kwargs["json"] == {"callback_query_id": "cb-1"}

    async def test_a_repeat_is_dropped(self):
        post = AsyncMock(return_value=api_response({"ok": True}))
        with patch("httpx2.AsyncClient.post", post):
            await run_press(build_press().model_dump())
            await run_press(build_press().model_dump())
        assert post.await_count == 1

    async def test_a_failing_receiver_still_acknowledges(self, caplog):
        async def broken(sender, press, **kwargs):
            raise RuntimeError("receiver bug")

        button_pressed.connect(broken, dispatch_uid="test_broken_press_receiver")
        post = AsyncMock(return_value=api_response({"ok": True}))
        try:
            with patch("httpx2.AsyncClient.post", post):
                await run_press(build_press().model_dump())
        finally:
            button_pressed.disconnect(dispatch_uid="test_broken_press_receiver")
        assert post.await_count == 1
        assert "receiver" in caplog.text


class TestTelegramListen:
    async def listen_until_stopped(self, bodies, **kwargs):
        on_event, on_press = AsyncMock(), AsyncMock()
        post = AsyncMock(side_effect=[*(api_response(body) for body in bodies), Stop()])
        with patch("httpx2.AsyncClient.post", post), pytest.raises(Stop):
            await TelegramIntegration().listen(on_event, on_press=on_press, **kwargs)
        return post, on_event, on_press

    async def test_messages_and_presses_are_handed_on_in_order(self):
        updates = {"ok": True, "result": [message_update(41), callback_update()]}
        post, on_event, on_press = await self.listen_until_stopped([{"ok": True, "result": {}}, updates])
        assert on_event.await_args.args[0].event_id == "41"
        assert on_press.await_args.args[0].press_id == "cb-1"
        last_poll = post.await_args_list[-1]
        assert last_poll.args[0].endswith("/getUpdates")
        assert last_poll.kwargs["json"]["offset"] == 42

    async def test_a_set_webhook_is_refused(self):
        post = AsyncMock(return_value=api_response({"ok": True, "result": {"url": "https://x"}}))
        with patch("httpx2.AsyncClient.post", post), pytest.raises(ListenRefused):
            await TelegramIntegration().listen(AsyncMock())
        assert post.await_count == 1

    async def test_a_set_webhook_is_removed_when_told_to(self):
        webhook = {"ok": True, "result": {"url": "https://x"}}
        post, _, _ = await self.listen_until_stopped([webhook, {"ok": True}], replace_webhook=True)
        methods = [call.args[0].rsplit("/", 1)[1] for call in post.await_args_list]
        assert methods == ["getWebhookInfo", "deleteWebhook", "getUpdates"]

    async def test_a_refused_poll_stops_listening(self):
        post = AsyncMock(
            side_effect=[
                api_response({"ok": True, "result": {}}),
                api_response({"ok": False, "description": "Conflict"}),
            ]
        )
        with patch("httpx2.AsyncClient.post", post), pytest.raises(ConnectionError):
            await TelegramIntegration().listen(AsyncMock())

    async def test_no_token_is_refused(self):
        with override_settings(AI_SDK_INTEGRATIONS={}), pytest.raises(ListenRefused):
            await TelegramIntegration().listen(AsyncMock())

    async def test_a_rejected_token_is_refused_at_the_webhook_check(self):
        unauthorized = {"ok": False, "error_code": 401, "description": "Unauthorized"}
        post = AsyncMock(return_value=api_response(unauthorized))
        with patch("httpx2.AsyncClient.post", post), pytest.raises(ListenRefused):
            await TelegramIntegration().listen(AsyncMock())
        assert post.await_count == 1

    async def test_a_rejected_token_is_refused_while_polling(self):
        post = AsyncMock(
            side_effect=[
                api_response({"ok": True, "result": {}}),
                api_response({"ok": False, "error_code": 404, "description": "Not Found"}),
            ]
        )
        with patch("httpx2.AsyncClient.post", post), pytest.raises(ListenRefused):
            await TelegramIntegration().listen(AsyncMock())

    async def test_a_transport_error_while_polling_ends_listen_for_the_command_to_retry(self):
        post = AsyncMock(
            side_effect=[api_response({"ok": True, "result": {}}), httpx2.ConnectError("down")]
        )
        with patch("httpx2.AsyncClient.post", post), pytest.raises(httpx2.ConnectError):
            await TelegramIntegration().listen(AsyncMock())


class TestDefaultListen:
    async def test_a_messenger_without_a_listen_mode_refuses(self):
        with pytest.raises(ListenRefused):
            await MessengerIntegration().listen(AsyncMock())


def slack_request(request_type, envelope_id, payload):
    return SocketModeRequest.from_dict(
        {"type": request_type, "envelope_id": envelope_id, "payload": payload}
    )


def slack_mention():
    return {
        "type": "event_callback",
        "event_id": "Ev1",
        "team_id": "T1",
        "event": {"type": "app_mention", "user": "U1", "text": "hi", "ts": "1", "channel": "C1"},
    }


def fake_socket_client():
    return Mock(send_socket_mode_response=AsyncMock())


def acknowledged(client):
    return [call.args[0].to_dict() for call in client.send_socket_mode_response.await_args_list]


@pytest.fixture
def socket_mode():
    client = Mock(
        socket_mode_request_listeners=[],
        issue_new_wss_url=AsyncMock(return_value="wss://slack.test/socket"),
        connect=AsyncMock(),
        close=AsyncMock(),
    )
    with patch(
        "django_ai_sdk.integrations.slack.integration.SocketModeClient", return_value=client
    ) as client_class:
        yield Mock(client=client, client_class=client_class)


class TestSlackListen:
    async def test_events_and_presses_are_handed_on_and_acknowledged(self):
        client, on_event, on_press = fake_socket_client(), AsyncMock(), AsyncMock()
        slack = SlackIntegration()
        for request in [
            slack_request("events_api", "e1", slack_mention()),
            slack_request("interactive", "e2", block_actions()),
        ]:
            await slack.receive_request(on_event, on_press, client, request)
        assert on_event.await_args.args[0].event_id == "Ev1"
        assert on_press.await_args.args[0].press_id == "tr-1"
        assert acknowledged(client) == [{"envelope_id": "e1"}, {"envelope_id": "e2"}]

    async def test_a_press_without_on_press_is_acknowledged_and_dropped(self):
        client, on_event = fake_socket_client(), AsyncMock()
        request = slack_request("interactive", "e2", block_actions())
        await SlackIntegration().receive_request(on_event, None, client, request)
        assert acknowledged(client) == [{"envelope_id": "e2"}]
        on_event.assert_not_awaited()

    async def test_an_unanswerable_event_is_acknowledged_and_dropped(self):
        client, on_event = fake_socket_client(), AsyncMock()
        mention = slack_mention()
        mention["event"]["bot_id"] = "B1"
        request = slack_request("events_api", "e1", mention)
        await SlackIntegration().receive_request(on_event, None, client, request)
        assert acknowledged(client) == [{"envelope_id": "e1"}]
        on_event.assert_not_awaited()

    async def test_it_connects_with_the_app_token_and_waits_until_cancelled(self, socket_mode):
        on_event = AsyncMock()
        listening = asyncio.create_task(SlackIntegration().listen(on_event))
        for _ in range(5):
            await asyncio.sleep(0)
        socket_mode.client.connect.assert_awaited_once()
        assert not listening.done()
        assert socket_mode.client_class.call_args.kwargs["app_token"] == "xapp-test"
        assert socket_mode.client.wss_uri == "wss://slack.test/socket"
        listener = socket_mode.client.socket_mode_request_listeners[0]
        client = fake_socket_client()
        await listener(client, slack_request("events_api", "e1", slack_mention()))
        assert on_event.await_args.args[0].event_id == "Ev1"
        listening.cancel()
        with pytest.raises(asyncio.CancelledError):
            await listening
        socket_mode.client.close.assert_awaited_once()

    async def test_no_app_token_is_refused(self):
        config = {"slack": {k: v for k, v in CONFIG["slack"].items() if k != "APP_TOKEN"}}
        with override_settings(AI_SDK_INTEGRATIONS=config), pytest.raises(ListenRefused):
            await SlackIntegration().listen(AsyncMock())

    async def test_a_refused_app_token_stops_listening(self, socket_mode):
        refusal = SlackApiError("refused", {"ok": False, "error": "invalid_auth"})
        socket_mode.client.issue_new_wss_url.side_effect = refusal
        with pytest.raises(ListenRefused, match="invalid_auth"):
            await SlackIntegration().listen(AsyncMock())
        socket_mode.client.connect.assert_not_awaited()
        socket_mode.client.close.assert_awaited_once()

    async def test_another_slack_error_ends_listen_for_the_command_to_retry(self, socket_mode):
        failure = SlackApiError("failed", {"ok": False, "error": "internal_error"})
        socket_mode.client.issue_new_wss_url.side_effect = failure
        with pytest.raises(SlackApiError):
            await SlackIntegration().listen(AsyncMock())
        socket_mode.client.close.assert_awaited_once()


@pytest.mark.django_db(transaction=True)
class TestListenCommand:
    async def test_every_messenger_with_listen_is_a_listener(self):
        register(DemoWebhookIntegration())
        names = [integration.name for integration in await get_listeners([])]
        assert sorted(names) == ["slack", "telegram"]

    async def test_names_pick_listeners(self):
        assert [i.name for i in await get_listeners(["slack"])] == ["slack"]

    async def test_an_unknown_name_is_an_error(self):
        with pytest.raises(CommandError):
            await get_listeners(["nope"])

    def test_nothing_to_listen_on_is_an_error(self):
        reset_registry()
        with pytest.raises(CommandError):
            call_command("ai_sdk_listen")

    async def test_a_refusal_stops_without_retrying(self, caplog):
        listen = AsyncMock(side_effect=ListenRefused("webhook set"))
        with patch.object(TelegramIntegration, "listen", listen):
            await keep_listening(TelegramIntegration(), replace_webhook=False)
        assert listen.await_count == 1
        assert "webhook set" in caplog.text

    async def test_a_failure_is_retried(self):
        listen = AsyncMock(side_effect=[ConnectionError("down"), ListenRefused("x")])
        with (
            patch.object(TelegramIntegration, "listen", listen),
            patch("asyncio.sleep", AsyncMock()),
        ):
            await keep_listening(TelegramIntegration(), replace_webhook=True)
        assert listen.await_count == 2
        assert listen.await_args.kwargs["replace_webhook"] is True

    async def test_the_wait_doubles_up_to_thirty_seconds(self):
        listen = AsyncMock(side_effect=[*[httpx2.ConnectError("down")] * 7, ListenRefused("x")])
        sleep = AsyncMock()
        with patch.object(TelegramIntegration, "listen", listen), patch("asyncio.sleep", sleep):
            await keep_listening(TelegramIntegration(), replace_webhook=False)
        assert [call.args[0] for call in sleep.await_args_list] == [1, 2, 4, 8, 16, 30, 30]

    async def test_a_transport_error_is_logged_by_type_only(self, caplog):
        error = httpx2.ConnectError("https://api.telegram.org/bot12345:AAtest/getUpdates")
        listen = AsyncMock(side_effect=[error, ListenRefused("x")])
        with (
            patch.object(TelegramIntegration, "listen", listen),
            patch("asyncio.sleep", AsyncMock()),
        ):
            await keep_listening(TelegramIntegration(), replace_webhook=False)
        assert "ConnectError" in caplog.text
        assert "12345:AAtest" not in caplog.text

    async def test_an_unexpected_failure_is_logged_with_its_traceback(self, caplog):
        listen = AsyncMock(side_effect=[RuntimeError("listener bug"), ListenRefused("x")])
        with (
            patch.object(TelegramIntegration, "listen", listen),
            patch("asyncio.sleep", AsyncMock()),
        ):
            await keep_listening(TelegramIntegration(), replace_webhook=False)
        assert listen.await_count == 2
        assert "listener bug" in caplog.text
        assert "Traceback" in caplog.text

    async def test_stale_connections_are_closed_before_each_attempt(self):
        listen = AsyncMock(side_effect=[ConnectionError("down"), ListenRefused("x")])
        close = Mock()
        with (
            patch.object(TelegramIntegration, "listen", listen),
            patch("asyncio.sleep", AsyncMock()),
            patch("django_ai_sdk.management.commands.ai_sdk_listen.close_old_connections", close),
        ):
            await keep_listening(TelegramIntegration(), replace_webhook=False)
        assert close.call_count == 2

    async def test_answers_and_presses_go_through_the_queue(self, enqueued):
        listen = AsyncMock(side_effect=ListenRefused("x"))
        with patch.object(TelegramIntegration, "listen", listen):
            await keep_listening(TelegramIntegration(), replace_webhook=False)
        assert listen.await_args.args[0].func is queue_listened_event
        assert listen.await_args.kwargs["on_press"].func is queue_listened_press

    async def test_stale_connections_are_closed_before_queueing(self, enqueued):
        close = Mock()
        event = InboundEvent(
            integration="telegram",
            event_id="1",
            text="hello",
            conversation_id="848151",
            external_user_id="848151",
        )
        with patch("django_ai_sdk.management.commands.ai_sdk_listen.close_old_connections", close):
            assert await queue_listened_event(TelegramIntegration(), event) is True
            assert await queue_listened_press(TelegramIntegration(), build_press()) is True
        assert close.call_count == 2
        enqueued.inbound.assert_awaited_once()
        enqueued.press.assert_awaited_once()

    def test_an_inline_task_backend_is_warned_about(self, caplog):
        warn_if_tasks_run_inline()
        assert "ImmediateBackend" in caplog.text
