from __future__ import annotations

import base64
import hashlib
import hmac

import pytest
from django.core.exceptions import ImproperlyConfigured
from django.test import override_settings
from django_ai_sdk.oversight.notifiers import (
    LogNotifier,
    WebhookNotifier,
    build_notifier,
    configured_notifiers,
)

EVENT = {"id": "evt_1", "type": "oversight.match", "rule": "r"}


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
