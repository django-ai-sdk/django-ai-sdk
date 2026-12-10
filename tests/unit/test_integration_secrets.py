from __future__ import annotations

import base64
import hashlib

from cryptography.fernet import Fernet
from django.test import override_settings
from django_ai_sdk.integrations.mcp.models import MCPServerConfig
from django_ai_sdk.integrations.secrets import decrypt, encrypt


def legacy_encrypt(secret: str, text: str) -> str:
    key = base64.urlsafe_b64encode(hashlib.sha256(secret.encode()).digest())
    return Fernet(key).encrypt(text.encode()).decode()


def test_a_value_round_trips():
    assert decrypt(encrypt("xoxb-token")) == "xoxb-token"


def test_the_stored_value_is_not_the_plain_text():
    assert "xoxb-token" not in encrypt("xoxb-token")


def test_an_empty_token_decrypts_to_empty():
    assert decrypt("") == ""


def test_a_value_written_before_the_helper_still_opens():
    with override_settings(SECRET_KEY="current"):
        assert decrypt(legacy_encrypt("current", "old-token")) == "old-token"


def test_a_value_written_with_a_fallback_key_still_opens():
    with override_settings(SECRET_KEY="old"):
        token = encrypt("bot-token")
    with override_settings(SECRET_KEY="new", SECRET_KEY_FALLBACKS=["old"]):
        assert decrypt(token) == "bot-token"


def test_writes_use_the_current_key_not_a_fallback():
    with override_settings(SECRET_KEY="new", SECRET_KEY_FALLBACKS=["old"]):
        token = encrypt("bot-token")
    with override_settings(SECRET_KEY="new", SECRET_KEY_FALLBACKS=[]):
        assert decrypt(token) == "bot-token"
    with override_settings(SECRET_KEY="old", SECRET_KEY_FALLBACKS=[]):
        assert decrypt(token) == ""


def test_a_value_no_key_opens_is_empty_and_logged(caplog):
    with override_settings(SECRET_KEY="old"):
        token = encrypt("bot-token")
    with override_settings(SECRET_KEY="new", SECRET_KEY_FALLBACKS=[]):
        assert decrypt(token) == ""
    assert "SECRET_KEY_FALLBACKS" in caplog.text
    assert "bot-token" not in caplog.text


def test_an_mcp_token_written_with_an_old_key_opens_after_a_key_change():
    row = MCPServerConfig(name="zendesk", url="https://example.com/mcp", auth="token")
    with override_settings(SECRET_KEY="old"):
        row.set_token("shared-token")
    with override_settings(SECRET_KEY="new", SECRET_KEY_FALLBACKS=["old"]):
        assert row.get_token() == "shared-token"


def test_the_log_line_names_the_value_by_its_label(caplog):
    with override_settings(SECRET_KEY="old"):
        token = encrypt("bot-token")
    with override_settings(SECRET_KEY="new", SECRET_KEY_FALLBACKS=[]):
        decrypt(token, label="MCPServerConfig 'zendesk' token")
    assert "MCPServerConfig 'zendesk' token" in caplog.text


def test_a_key_change_takes_effect_despite_the_cached_fernet():
    with override_settings(SECRET_KEY="first"):
        token = encrypt("bot-token")
        assert decrypt(token) == "bot-token"
    with override_settings(SECRET_KEY="second", SECRET_KEY_FALLBACKS=[]):
        assert decrypt(token) == ""
