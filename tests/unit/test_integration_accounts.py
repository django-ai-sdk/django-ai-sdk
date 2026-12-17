from __future__ import annotations

import json
import pickle
from unittest.mock import AsyncMock, Mock, patch

import pytest
from django.core.cache import cache
from django.core.exceptions import ValidationError
from django.test import override_settings
from django_ai_sdk import models as sdk_models
from django_ai_sdk.integrations.mcp.models import MCPServerConfig
from django_ai_sdk.integrations.models import IntegrationAccount
from django_ai_sdk.integrations.secrets import decrypt as decrypt_secrets
from django_ai_sdk.integrations.registry import (
    get_all_integrations,
    get_integrations,
    register,
    reset_registry,
)
from django_ai_sdk.integrations.telegram.integration import TelegramIntegration
from django_ai_sdk.integrations.webhooks.views import receive

from tests.factories.db import UserFactory

pytestmark = [pytest.mark.django_db(transaction=True), pytest.mark.usefixtures("public_dns")]

SECRETS = {
    "BOT_TOKEN": "777:support",
    "WEBHOOK_SECRET": "support-secret",
    "ALLOW_FROM": "*",
    "AGENT": "a.b.C",
}


@pytest.fixture(autouse=True)
def registered_telegram():
    reset_registry()
    cache.clear()
    register(TelegramIntegration())
    yield
    reset_registry()
    cache.clear()


def build_account(
    name="telegram-support", integration_type="telegram", secrets=None, **fields
):
    account = IntegrationAccount(integration_type=integration_type, name=name, **fields)
    account.set_secrets(SECRETS if secrets is None else secrets)
    return account


def build_update_request(rf, name, secret):
    return rf.post(
        f"/api/integrations/{name}/webhook/",
        data=json.dumps(
            {
                "update_id": 5,
                "message": {
                    "message_id": 11,
                    "from": {"id": 848151, "is_bot": False},
                    "chat": {"id": 848151, "type": "private"},
                    "text": "hello",
                },
            }
        ).encode(),
        content_type="application/json",
        HTTP_X_TELEGRAM_BOT_API_SECRET_TOKEN=secret,
    )


class TestSecrets:
    def test_secrets_round_trip_with_upper_cased_keys(self):
        account = build_account(secrets={"bot_token": "777:support"})
        assert account.get_secrets() == {"BOT_TOKEN": "777:support"}

    def test_secrets_are_stored_encrypted(self):
        assert "777:support" not in build_account().secrets

    def test_no_secrets_store_nothing(self):
        account = build_account(secrets={})
        assert account.secrets == ""
        assert account.get_secrets() == {}

    def test_secrets_written_with_an_old_key_open_through_the_fallbacks(self):
        with override_settings(SECRET_KEY="old"):
            account = build_account()
        with override_settings(SECRET_KEY="new", SECRET_KEY_FALLBACKS=["old"]):
            assert account.get_secrets()["BOT_TOKEN"] == "777:support"

    def test_the_decrypted_secrets_are_read_once(self):
        account = build_account()
        with patch(
            "django_ai_sdk.integrations.models.decrypt", wraps=decrypt_secrets
        ) as decrypt_spy:
            account.get_secrets()
            account.get_secrets()
        assert decrypt_spy.call_count == 1

    def test_setting_secrets_drops_the_cached_ones(self):
        account = build_account()
        account.get_secrets()
        account.set_secrets({"BOT_TOKEN": "777:rotated"})
        assert account.get_secrets() == {"BOT_TOKEN": "777:rotated"}

    def test_a_pickled_row_carries_no_decrypted_secrets(self):
        account = build_account()
        account.get_secrets()
        assert b"777:support" not in pickle.dumps(account)

    def test_the_core_models_module_exports_the_account(self):
        assert sdk_models.IntegrationAccount is IntegrationAccount


class TestToIntegration:
    def test_it_builds_the_integration_types_class_under_the_rows_name(self):
        integration = build_account(label="Support bot").to_integration()
        assert isinstance(integration, TelegramIntegration)
        assert integration.name == "telegram-support"
        assert integration.label == "Support bot"

    def test_an_unlabelled_row_keeps_the_integration_types_label(self):
        assert build_account().to_integration().label == "Telegram"

    def test_a_rows_threads_name_its_integration_type_as_source(self):
        from django_ai_sdk.integrations.webhooks.tasks import get_source

        assert get_source(build_account().to_integration()) == "telegram"
        assert get_source(TelegramIntegration()) == "telegram"

    def test_an_unregistered_integration_type_builds_nothing(self, caplog):
        assert build_account(integration_type="discord").to_integration() is None
        assert "discord" in caplog.text

    def test_the_registered_instance_is_left_alone(self):
        build_account().to_integration()
        assert TelegramIntegration().name == "telegram"


class TestSecretLookup:
    def test_the_row_answers_first(self):
        integration = build_account().to_integration()
        assert integration.secret("BOT_TOKEN") == "777:support"

    def test_a_key_the_row_lacks_falls_back_to_the_settings_entry_of_its_name(self):
        config = {"telegram-support": {"RUN_AS": "bot@example.com"}}
        with override_settings(AI_SDK_INTEGRATIONS=config):
            integration = build_account().to_integration()
            assert integration.secret("RUN_AS") == "bot@example.com"
            assert integration.secret("BOT_TOKEN") == "777:support"

    def test_the_settings_entry_of_its_integration_type_is_never_read(self):
        config = {"telegram": {"BOT_TOKEN": "1:other-bot", "RUN_AS": "other@example.com"}}
        with override_settings(AI_SDK_INTEGRATIONS=config):
            integration = build_account(secrets={"WEBHOOK_SECRET": "s"}).to_integration()
            assert integration.secret("BOT_TOKEN") == ""
            assert integration.secret("RUN_AS") == ""

    def test_the_rows_allowlist_admits_senders(self):
        integration = build_account(secrets={**SECRETS, "ALLOW_FROM": ["42"]}).to_integration()
        assert integration.has_audience()
        assert integration.admits("ALLOW_FROM", "42")
        assert not integration.admits("ALLOW_FROM", "43")

    def test_a_complete_row_has_no_detail(self):
        assert build_account().to_integration().detail is None

    def test_a_row_without_its_token_names_it(self):
        integration = build_account(secrets={"ALLOW_FROM": "*", "AGENT": "a.b.C"}).to_integration()
        assert "BOT_TOKEN" in integration.detail


class TestRegistry:
    async def test_an_enabled_row_is_an_integration(self):
        await build_account().asave()
        integration = (await get_integrations(["telegram-support"]))["telegram-support"]
        assert isinstance(integration, TelegramIntegration)

    async def test_a_disabled_row_is_not(self):
        await build_account(enabled=False).asave()
        assert "telegram-support" not in await get_all_integrations()

    async def test_a_row_of_an_unregistered_integration_type_is_skipped(self):
        await build_account(integration_type="discord").asave()
        assert "telegram-support" not in await get_all_integrations()

    async def test_the_installed_app_wins_over_a_row_of_the_same_name(self, caplog):
        await build_account(name="telegram").asave()
        integrations = await get_all_integrations()
        assert integrations["telegram"].account is None
        assert "telegram" in caplog.text

    async def test_an_mcp_row_wins_over_an_account_of_the_same_name(self):
        await MCPServerConfig.objects.acreate(name="shared", url="https://x", auth="static")
        await build_account(name="shared").asave()
        integrations = await get_all_integrations()
        assert not isinstance(integrations["shared"], TelegramIntegration)

    async def test_saving_a_row_refreshes_the_registry(self):
        account = build_account()
        await account.asave()
        await get_all_integrations()
        account.set_secrets({**SECRETS, "BOT_TOKEN": "777:rotated"})
        await account.asave()
        integration = (await get_all_integrations())["telegram-support"]
        assert integration.secret("BOT_TOKEN") == "777:rotated"

    async def test_deleting_a_row_removes_it(self):
        account = build_account()
        await account.asave()
        assert "telegram-support" in await get_all_integrations()
        await account.adelete()
        assert "telegram-support" not in await get_all_integrations()


class TestWebhook:
    @pytest.fixture
    def enqueue(self):
        stub = Mock(aenqueue=AsyncMock())
        with patch("django_ai_sdk.integrations.webhooks.inbound.handle_inbound", stub):
            yield stub.aenqueue

    async def test_a_row_is_served_on_its_own_name(self, rf, enqueue):
        await build_account().asave()
        response = await receive(
            build_update_request(rf, "telegram-support", "support-secret"), "telegram-support"
        )
        assert response.status_code == 200
        assert enqueue.await_args.args[0]["integration"] == "telegram-support"

    async def test_the_rows_own_secret_gates_it(self, rf, enqueue):
        await build_account().asave()
        response = await receive(build_update_request(rf, "telegram-support", "guess"), "telegram-support")
        assert response.status_code == 401
        enqueue.assert_not_awaited()

    async def test_a_row_missing_its_webhook_secret_is_not_found(self, rf, enqueue):
        await build_account(secrets={"BOT_TOKEN": "777:support", "ALLOW_FROM": "*"}).asave()
        response = await receive(build_update_request(rf, "telegram-support", ""), "telegram-support")
        assert response.status_code == 404

    async def test_a_disabled_row_is_not_found(self, rf, enqueue):
        await build_account(enabled=False).asave()
        response = await receive(
            build_update_request(rf, "telegram-support", "support-secret"), "telegram-support"
        )
        assert response.status_code == 404



class TestClean:
    def test_a_registered_integration_type_and_a_free_name_pass(self):
        build_account().full_clean()

    def test_an_unregistered_integration_type_is_refused(self):
        with pytest.raises(ValidationError) as error:
            build_account(integration_type="discord").full_clean()
        assert "integration_type" in error.value.message_dict

    def test_the_name_of_a_code_registered_integration_is_refused(self):
        with pytest.raises(ValidationError) as error:
            build_account(name="telegram").full_clean()
        assert "name" in error.value.message_dict

    def test_the_name_of_an_mcp_row_is_refused(self):
        MCPServerConfig.objects.create(name="shared", url="https://x", auth="static")
        with pytest.raises(ValidationError) as error:
            build_account(name="shared").full_clean()
        assert "name" in error.value.message_dict


class TestOwner:
    def test_deleting_the_owner_keeps_the_row(self):
        owner = UserFactory.create(email="owner@example.com")
        account = build_account(owner=owner)
        account.save()
        owner.delete()
        account.refresh_from_db()
        assert account.owner_id is None
