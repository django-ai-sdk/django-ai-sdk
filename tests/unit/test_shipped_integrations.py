from __future__ import annotations

import re

import pytest
from django.utils.module_loading import import_string
from django_ai_sdk.integrations.base import IntegrationStatus
from django_ai_sdk.integrations.icons import get_icon_url
from django_ai_sdk.integrations.mcp.loader import DynamicMCPIntegration
from django_ai_sdk.integrations.registry import get_all_integrations, reset_registry

SHIPPED = [
    ("django_ai_sdk.integrations.github.apps.GitHubConfig", "github", "token"),
    ("django_ai_sdk.integrations.linear.apps.LinearConfig", "linear", "token"),
    ("django_ai_sdk.integrations.notion.apps.NotionConfig", "notion", "oauth"),
    ("django_ai_sdk.integrations.aws_knowledge.apps.AWSKnowledgeConfig", "aws_knowledge", "static"),
    ("django_ai_sdk.integrations.atlassian.apps.AtlassianConfig", "atlassian", "oauth"),
    ("django_ai_sdk.integrations.box.apps.BoxConfig", "box", "oauth"),
    ("django_ai_sdk.integrations.calendly.apps.CalendlyConfig", "calendly", "oauth"),
    ("django_ai_sdk.integrations.canva.apps.CanvaConfig", "canva", "oauth"),
    ("django_ai_sdk.integrations.cloudflare_docs.apps.CloudflareDocsConfig", "cloudflare_docs", "static"),
    ("django_ai_sdk.integrations.cloudinary.apps.CloudinaryConfig", "cloudinary", "oauth"),
    ("django_ai_sdk.integrations.figma.apps.FigmaConfig", "figma", "oauth"),
    ("django_ai_sdk.integrations.google_bigquery.apps.GoogleBigQueryConfig", "google_bigquery", "token"),
    ("django_ai_sdk.integrations.hubspot.apps.HubSpotConfig", "hubspot", "token"),
    ("django_ai_sdk.integrations.hugging_face.apps.HuggingFaceConfig", "hugging_face", "static"),
    ("django_ai_sdk.integrations.intercom.apps.IntercomConfig", "intercom", "oauth"),
    ("django_ai_sdk.integrations.mercado_libre.apps.MercadoLibreConfig", "mercado_libre", "token"),
    ("django_ai_sdk.integrations.paypal.apps.PayPalConfig", "paypal", "oauth"),
    ("django_ai_sdk.integrations.sentry.apps.SentryConfig", "sentry", "oauth"),
    ("django_ai_sdk.integrations.square.apps.SquareConfig", "square", "oauth"),
    ("django_ai_sdk.integrations.stack_overflow.apps.StackOverflowConfig", "stack_overflow", "oauth"),
    ("django_ai_sdk.integrations.stripe.apps.StripeConfig", "stripe", "oauth"),
    ("django_ai_sdk.integrations.wix.apps.WixConfig", "wix", "oauth"),
    ("django_ai_sdk.integrations.zoom.apps.ZoomConfig", "zoom", "oauth"),
    ("django_ai_sdk.integrations.weather.apps.WeatherConfig", "weather", None),
]

NOT_ON_SIMPLE_ICONS = {"aws_knowledge", "canva", "mercado_libre"}


@pytest.fixture(autouse=True)
def clean_registry():
    reset_registry()
    get_icon_url.cache_clear()
    yield
    reset_registry()
    get_icon_url.cache_clear()


def run_app_ready(config_path):
    config_class = import_string(config_path)
    module = import_string(f"{config_class.name}.apps")
    config_class(config_class.name, module).ready()


@pytest.mark.parametrize(("config_path", "expected_name", "auth"), SHIPPED)
class TestShippedIntegrationApps:
    def test_appconfig_is_the_default_for_its_module(self, config_path, expected_name, auth):
        config_class = import_string(config_path)

        assert config_class.default is True
        assert config_class.name.endswith(f".{expected_name}")

    def test_app_label_is_namespaced(self, config_path, expected_name, auth):
        config_class = import_string(config_path)

        assert config_class.label == f"django_ai_sdk_{expected_name}"

    async def test_ready_registers_it_under_the_expected_name(
        self, config_path, expected_name, auth, settings
    ):
        settings.AI_SDK_INTEGRATIONS = {expected_name: {"TOKEN": "test-token"}}
        run_app_ready(config_path)

        registered = await get_all_integrations()
        assert expected_name in registered
        assert registered[expected_name].name == expected_name

    def test_declares_its_auth_kind(self, config_path, expected_name, auth):
        if auth is None:
            pytest.skip("API-backed integration, no MCP auth kind")
        integration_class = import_string(import_string(config_path).integration)

        assert integration_class.auth == auth
        assert integration_class.url.startswith("https://")

    def test_fills_its_catalogue_entry(self, config_path, expected_name, auth):
        if auth is None:
            pytest.skip("API-backed integration, no catalogue entry")
        config_class = import_string(config_path)
        integration_class = import_string(config_class.integration)

        assert integration_class.category
        assert integration_class.description
        assert integration_class.homepage.startswith("https://")
        if expected_name in NOT_ON_SIMPLE_ICONS:
            assert integration_class.simple_icon == ""
        else:
            assert re.fullmatch(r"[a-z0-9]+", integration_class.simple_icon)


@pytest.mark.django_db
@pytest.mark.parametrize("integrations_url", ["/api/integrations/", "/drf/integrations/"])
class TestCatalogueFieldsInTheList:
    @pytest.fixture(autouse=True)
    def offline_status(self, monkeypatch):
        async def get_status(self, user=None, agent=None):
            return IntegrationStatus.ACTIVE

        async def get_tool_names(self, user=None):
            return []

        monkeypatch.setattr(DynamicMCPIntegration, "get_status", get_status)
        monkeypatch.setattr(DynamicMCPIntegration, "get_tool_names", get_tool_names)

    def get_rows(self, client, django_user_model, integrations_url):
        client.force_login(django_user_model.objects.create(email="user@example.com"))
        response = client.get(integrations_url)
        assert response.status_code == 200, response.content
        return {row["name"]: row for row in response.json()}

    def test_a_vendor_integration_returns_its_catalogue_entry(
        self, client, django_user_model, settings, integrations_url
    ):
        settings.AI_SDK_INTEGRATIONS = {"stripe": {"TOKEN": "sk"}}
        run_app_ready("django_ai_sdk.integrations.stripe.apps.StripeConfig")

        stripe = self.get_rows(client, django_user_model, integrations_url)["stripe"]

        assert stripe["category"] == "commerce"
        assert stripe["description"] == "Manage Stripe customers, payments, invoices and subscriptions."
        assert stripe["homepage"] == "https://stripe.com"
        assert stripe["icon_url"] == ""

    def test_a_fetched_icon_returns_its_static_url(
        self, client, django_user_model, settings, static_root, integrations_url
    ):
        icon = static_root / "django_ai_sdk/integrations/icons/stripe.svg"
        icon.parent.mkdir(parents=True)
        icon.write_text("<svg></svg>")
        settings.AI_SDK_INTEGRATIONS = {"stripe": {"TOKEN": "sk"}}
        run_app_ready("django_ai_sdk.integrations.stripe.apps.StripeConfig")

        stripe = self.get_rows(client, django_user_model, integrations_url)["stripe"]

        assert stripe["icon_url"].endswith("/django_ai_sdk/integrations/icons/stripe.svg")

    def test_an_integration_without_an_entry_returns_empty_fields(
        self, client, django_user_model, integrations_url
    ):
        run_app_ready("django_ai_sdk.integrations.weather.apps.WeatherConfig")

        weather = self.get_rows(client, django_user_model, integrations_url)["weather"]

        assert weather["category"] == ""
        assert weather["description"] == ""
        assert weather["homepage"] == ""
        assert weather["icon_url"] == ""


class TestBootSafety:
    async def test_a_vendor_without_client_registration_needs_a_client_id(self, settings):
        settings.AI_SDK_INTEGRATIONS = {}
        run_app_ready("django_ai_sdk.integrations.box.apps.BoxConfig")

        integration = (await get_all_integrations())["box"]
        assert "CLIENT_ID" in integration.detail

    async def test_a_vendor_without_client_registration_works_with_a_client_id(self, settings):
        settings.AI_SDK_INTEGRATIONS = {"box": {"CLIENT_ID": "id", "CLIENT_SECRET": "secret"}}
        run_app_ready("django_ai_sdk.integrations.box.apps.BoxConfig")

        integration = (await get_all_integrations())["box"]
        assert not integration.detail
        assert integration.connect_kind == "oauth"

    async def test_a_missing_token_registers_for_each_user_to_connect(self, settings):
        settings.AI_SDK_INTEGRATIONS = {}
        run_app_ready("django_ai_sdk.integrations.linear.apps.LinearConfig")

        integration = (await get_all_integrations())["linear"]
        assert not integration.detail
        assert integration.supports_connect is True
        assert integration.connect_kind == "api_key"
        assert await integration.get_tools() == []

    async def test_a_malformed_settings_entry_does_not_break_ready(self, settings, caplog):
        settings.AI_SDK_INTEGRATIONS = {"linear": "should-have-been-a-dict"}
        run_app_ready("django_ai_sdk.integrations.linear.apps.LinearConfig")

        assert "linear" in await get_all_integrations()
        assert "AI_SDK_INTEGRATIONS['linear']" in caplog.text


class TestPerDeploymentOverrides:
    async def test_url_and_tools_come_from_settings_when_set(self, settings):
        settings.AI_SDK_INTEGRATIONS = {
            "linear": {
                "TOKEN": "lin",
                "URL": "https://mcp.internal.example/linear",
                "TOOLS": ["list_issues", "create_issue"],
            },
        }
        run_app_ready("django_ai_sdk.integrations.linear.apps.LinearConfig")

        integration = (await get_all_integrations())["linear"]
        assert not integration.detail
        assert integration.config.url == "https://mcp.internal.example/linear"
        assert integration.config.tools == ["list_issues", "create_issue"]

    async def test_class_attributes_are_the_default(self, settings):
        settings.AI_SDK_INTEGRATIONS = {"linear": {"TOKEN": "lin"}}
        run_app_ready("django_ai_sdk.integrations.linear.apps.LinearConfig")

        integration = (await get_all_integrations())["linear"]
        assert integration.config.url == "https://mcp.linear.app/mcp"
        assert integration.config.tools == ["list_issues"]

    async def test_github_defaults_to_a_shared_token(self, settings):
        settings.AI_SDK_INTEGRATIONS = {"github": {"TOKEN": "ghp_shared"}}
        run_app_ready("django_ai_sdk.integrations.github.apps.GitHubConfig")

        integration = (await get_all_integrations())["github"]
        assert integration.kind == "token"
        assert integration.supports_connect is False
        assert integration.connect_kind is None

    async def test_github_switches_to_per_user_oauth_from_settings(self, settings):
        settings.AI_SDK_INTEGRATIONS = {
            "github": {
                "AUTH": "oauth",
                "CLIENT_ID": "gh-client",
                "CLIENT_SECRET": "gh-secret",
            },
        }
        run_app_ready("django_ai_sdk.integrations.github.apps.GitHubConfig")

        integration = (await get_all_integrations())["github"]
        assert not integration.detail
        assert integration.kind == "oauth"
        assert integration.supports_connect is True
        assert integration.connect_kind == "oauth"

    async def test_an_unknown_auth_is_named_rather_than_silently_static(self, settings):
        settings.AI_SDK_INTEGRATIONS = {"github": {"AUTH": "0auth", "TOKEN": "ghp"}}
        run_app_ready("django_ai_sdk.integrations.github.apps.GitHubConfig")

        integration = (await get_all_integrations())["github"]
        assert integration.detail
        assert "0auth" in integration.detail
        assert await integration.get_tools() == []

    async def test_an_unrecognised_key_is_named(self, settings, caplog):
        settings.AI_SDK_INTEGRATIONS = {"linear": {"TOKENS": "lin"}}
        run_app_ready("django_ai_sdk.integrations.linear.apps.LinearConfig")

        assert "TOKENS" in caplog.text
        assert "linear" in await get_all_integrations()


class TestMissingMCPApp:
    async def test_reports_the_missing_app_instead_of_appearing_healthy(
        self, settings, monkeypatch
    ):
        from django.apps import apps as django_apps

        monkeypatch.setattr(
            django_apps, "is_installed", lambda name: name != "django_ai_sdk.integrations.mcp"
        )
        settings.AI_SDK_INTEGRATIONS = {"linear": {"TOKEN": "lin"}}
        run_app_ready("django_ai_sdk.integrations.linear.apps.LinearConfig")

        integration = (await get_all_integrations())["linear"]
        assert integration.detail
        assert "INSTALLED_APPS" in integration.detail
        assert await integration.get_tools() == []

    async def test_a_config_error_still_wins_the_report(self, settings, monkeypatch):
        from django.apps import apps as django_apps

        monkeypatch.setattr(
            django_apps, "is_installed", lambda name: name != "django_ai_sdk.integrations.mcp"
        )
        settings.AI_SDK_INTEGRATIONS = {"linear": {"AUTH": "0auth"}}
        run_app_ready("django_ai_sdk.integrations.linear.apps.LinearConfig")

        assert "0auth" in (await get_all_integrations())["linear"].detail


class TestOrphanedConfig:
    async def test_config_without_an_installed_app_is_named(self, settings, caplog):
        settings.AI_SDK_INTEGRATIONS = {"zendesk": {"TOKEN": "zd"}}

        await get_all_integrations()

        assert "zendesk" in caplog.text
        assert "INSTALLED_APPS" in caplog.text

    async def test_warns_only_once_per_process(self, settings, caplog):
        settings.AI_SDK_INTEGRATIONS = {"zendesk": {"TOKEN": "zd"}}

        await get_all_integrations()
        await get_all_integrations()

        assert caplog.text.count("no installed app registers them") == 1

    async def test_silent_when_every_entry_has_its_app(self, settings, caplog):
        settings.AI_SDK_INTEGRATIONS = {"linear": {"TOKEN": "lin"}}
        run_app_ready("django_ai_sdk.integrations.linear.apps.LinearConfig")

        await get_all_integrations()

        assert "no installed app registers them" not in caplog.text
