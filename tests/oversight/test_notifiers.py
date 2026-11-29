from __future__ import annotations

import base64
import hashlib
import hmac

from django_ai_sdk.oversight.notifiers import WebhookNotifier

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
