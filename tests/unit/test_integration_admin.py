from __future__ import annotations

from unittest.mock import patch

import pytest
from django.contrib.admin.sites import AdminSite
from django_ai_sdk.integrations.models import IntegrationAccount, LinkedAccount
from django_ai_sdk.integrations.registry import register, reset_registry
from django_ai_sdk.integrations.telegram.integration import TelegramIntegration

with patch("django.contrib.admin.sites.site", AdminSite()):
    from django_ai_sdk.admin import (
        IntegrationAccountAdmin,
        IntegrationAccountForm,
        LinkedAccountAdmin,
    )

pytestmark = pytest.mark.django_db

SECRETS = {"BOT_TOKEN": "777:support", "WEBHOOK_SECRET": "support-secret", "ALLOW_FROM": "*"}


@pytest.fixture(autouse=True)
def registered_telegram():
    reset_registry()
    register(TelegramIntegration())
    yield
    reset_registry()


def build_account(**fields):
    account = IntegrationAccount(integration_type="telegram", name="telegram-support", **fields)
    account.set_secrets(SECRETS)
    return account


def form_data(**overrides):
    return {
        "integration_type": "telegram",
        "name": "telegram-support",
        "label": "",
        "new_secrets": "",
        "enabled": "on",
        "owner": "",
        **overrides,
    }


class TestAdminForm:
    def test_a_blank_box_keeps_the_stored_secrets(self):
        account = build_account()
        account.save()
        form = IntegrationAccountForm(data=form_data(), instance=account)
        assert form.is_valid(), form.errors
        form.save()
        account.refresh_from_db()
        assert account.get_secrets() == SECRETS

    def test_an_object_replaces_the_stored_secrets(self):
        account = build_account()
        account.save()
        form = IntegrationAccountForm(
            data=form_data(new_secrets='{"BOT_TOKEN": "777:new"}'), instance=account
        )
        assert form.is_valid(), form.errors
        form.save()
        account.refresh_from_db()
        assert account.get_secrets() == {"BOT_TOKEN": "777:new"}

    def test_an_empty_object_clears_the_stored_secrets(self):
        account = build_account()
        account.save()
        form = IntegrationAccountForm(data=form_data(new_secrets="{}"), instance=account)
        assert form.is_valid(), form.errors
        form.save()
        account.refresh_from_db()
        assert account.secrets == ""

    def test_anything_but_an_object_is_refused(self):
        form = IntegrationAccountForm(data=form_data(new_secrets='["777:new"]'))
        assert not form.is_valid()
        assert "new_secrets" in form.errors

    def test_the_form_never_renders_the_stored_values(self):
        account = build_account()
        account.save()
        html = str(IntegrationAccountForm(instance=account))
        assert "777:support" not in html
        assert "support-secret" not in html

    def test_the_admin_shows_the_stored_keys_only(self):
        model_admin = IntegrationAccountAdmin(IntegrationAccount, AdminSite())
        shown = model_admin.stored_secret_keys(build_account())
        assert shown == "ALLOW_FROM, BOT_TOKEN, WEBHOOK_SECRET"
        assert "777:support" not in shown


class TestLinkedAccountAdmin:
    def test_it_lists_who_is_linked_where(self):
        model_admin = LinkedAccountAdmin(LinkedAccount, AdminSite())
        assert model_admin.list_display == (
            "user",
            "integration_name",
            "external_user_id",
            "created_at",
        )
        assert model_admin.raw_id_fields == ("user",)
        assert model_admin.list_filter == ("integration_name",)
