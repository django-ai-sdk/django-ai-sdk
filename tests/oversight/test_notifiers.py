from __future__ import annotations

import base64
import hashlib
import hmac
from unittest.mock import AsyncMock, patch

import httpx2
import pytest
from django.core.exceptions import ImproperlyConfigured
from django.test import override_settings
from django_ai_sdk.oversight.notifiers import (
    LogNotifier,
    WebhookNotifier,
    build_notifier,
    configured_notifiers,
    send_to_notifiers,
)
from standardwebhooks.webhooks import Webhook
from tenacity import wait_none

EVENT = {"id": "evt_1", "type": "oversight.match", "rule": "r"}
URL = "https://example.test/hook"


def answered(status: int) -> httpx2.Response:
    return httpx2.Response(status, request=httpx2.Request("POST", URL))


def expected_signature(key: bytes, headers: dict[str, str], body: bytes) -> str:
    signed = f"{headers['webhook-id']}.{headers['webhook-timestamp']}.".encode() + body
    return "v1," + base64.b64encode(hmac.new(key, signed, hashlib.sha256).digest()).decode()


class TestWebhookSigning:
    def test_a_whsec_secret_signs_with_its_base64_decoded_key(self):
        key = b"a key of raw bytes \x00\xff"
        secret = "whsec_" + base64.b64encode(key).decode()
        body, headers = WebhookNotifier("https://example.test/hook", secret=secret).build_request(
            EVENT
        )
        assert headers["webhook-id"] == "evt_1"
        assert headers["webhook-timestamp"].isdigit()
        assert headers["webhook-signature"] == expected_signature(key, headers, body)

    def test_a_plain_secret_signs_with_its_raw_bytes(self):
        secret = "whsec-looking-but-plain"
        body, headers = WebhookNotifier("https://example.test/hook", secret=secret).build_request(
            EVENT
        )
        assert headers["webhook-signature"] == expected_signature(secret.encode(), headers, body)

    def test_no_secret_sends_no_signature_headers(self):
        _, headers = WebhookNotifier("https://example.test/hook").build_request(EVENT)
        assert headers["webhook-id"] == "evt_1"
        assert "webhook-signature" not in headers
        assert "webhook-timestamp" not in headers


class TestStandardWebhooksReceivers:
    def test_a_whsec_secret_verifies(self):
        secret = "whsec_" + base64.b64encode(b"a key of raw bytes \x00\xff").decode()
        body, headers = WebhookNotifier(URL, secret=secret).build_request(EVENT)
        assert Webhook(secret).verify(body, headers) == EVENT

    def test_a_plain_secret_verifies_when_passed_encoded(self):
        secret = "a plain secret"
        body, headers = WebhookNotifier(URL, secret=secret).build_request(EVENT)
        assert Webhook(secret.encode()).verify(body, headers) == EVENT


class TestNotifierSettings:
    def test_a_dict_builds_its_class_with_the_other_keys(self):
        url = "https://example.test/hook"
        hook = build_notifier({"class": "WebhookNotifier", "url": url, "secret": "s", "name": "siem"})
        assert (type(hook), hook.url, hook.secret, hook.name) == (WebhookNotifier, url, "s", "siem")

    @pytest.mark.parametrize(
        "spec",
        [
            "LogNotifier",
            LogNotifier(),
            LogNotifier,
            {"name": "log"},
            {"class": LogNotifier},
            {"class": ""},
        ],
        ids=["name", "instance", "class", "no-class", "class-object", "empty-class"],
    )
    def test_anything_but_a_class_dict_is_refused(self, spec):
        with pytest.raises(ImproperlyConfigured, match="dict"):
            build_notifier(spec)

    def test_an_entry_that_is_not_a_dict_is_left_out_and_the_rest_built(self):
        notifiers = ["LogNotifier", {"class": "LogNotifier", "name": "kept"}]
        with override_settings(AI_SDK_OVERSIGHT={"NOTIFIERS": notifiers}):
            assert [n.name for n in configured_notifiers()] == ["kept"]

    def test_a_broken_entry_does_not_log_its_secret(self, caplog):
        broken = {"class": "WebhookNotifier", "url": URL, "secret": "s3cr3t", "typo": 1}
        with override_settings(AI_SDK_OVERSIGHT={"NOTIFIERS": [broken]}):
            assert configured_notifiers() == []

        assert "WebhookNotifier" in caplog.text
        assert "s3cr3t" not in caplog.text


@pytest.fixture
def post():
    with (
        patch.object(WebhookNotifier, "retry_wait", wait_none()),
        patch.object(httpx2.AsyncClient, "post", AsyncMock()) as post,
    ):
        yield post


class TestWebhookRetries:
    async def test_a_503_is_sent_again_until_it_succeeds(self, post):
        post.side_effect = [answered(503), answered(200)]
        await WebhookNotifier(URL).send(EVENT)
        assert post.await_count == 2

    async def test_a_429_is_sent_again(self, post):
        post.side_effect = [answered(429), answered(204)]
        await WebhookNotifier(URL).send(EVENT)
        assert post.await_count == 2

    async def test_a_transport_error_is_sent_again(self, post):
        post.side_effect = [httpx2.ConnectError("down"), answered(200)]
        await WebhookNotifier(URL).send(EVENT)
        assert post.await_count == 2

    async def test_another_4xx_is_not_sent_again(self, post):
        post.side_effect = [answered(400), answered(200)]
        with pytest.raises(httpx2.HTTPStatusError):
            await WebhookNotifier(URL).send(EVENT)
        assert post.await_count == 1

    async def test_it_gives_up_after_its_attempts_and_raises(self, post):
        post.return_value = answered(503)
        with pytest.raises(httpx2.HTTPStatusError):
            await WebhookNotifier(URL).send(EVENT)
        assert post.await_count == 3
        post.reset_mock()
        with pytest.raises(httpx2.HTTPStatusError):
            await build_notifier({"class": "WebhookNotifier", "url": URL, "attempts": 1}).send(EVENT)
        assert post.await_count == 1

    async def test_each_attempt_is_signed_again_under_the_same_webhook_id(self, post):
        post.side_effect = [answered(503), answered(200)]
        with patch("django_ai_sdk.oversight.notifiers.time.time", side_effect=[1000.0, 1007.0]):
            await WebhookNotifier(URL, secret="s").send(EVENT)
        first, again = (call.kwargs["headers"] for call in post.await_args_list)
        assert first["webhook-id"] == again["webhook-id"] == "evt_1"
        assert (first["webhook-timestamp"], again["webhook-timestamp"]) == ("1000", "1007")
        assert first["webhook-signature"] != again["webhook-signature"]

    async def test_one_failing_notifier_does_not_stop_the_others(self, post):
        post.side_effect = [answered(400), answered(200)]
        notifiers = [
            {"class": "WebhookNotifier", "url": URL, "name": "broken"},
            {"class": "WebhookNotifier", "url": URL, "name": "working"},
        ]
        with override_settings(AI_SDK_OVERSIGHT={"NOTIFIERS": notifiers}):
            await send_to_notifiers(EVENT)
        assert post.await_count == 2
