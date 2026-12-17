from __future__ import annotations

import httpx
import pytest
from django.core.management import call_command
from django.utils.module_loading import import_string
from django_ai_sdk.integrations.icons import get_icon_url, is_safe_svg
from django_ai_sdk.management.commands import fetch_integration_icons

STRIPE_SVG = b'<svg role="img" viewBox="0 0 24 24"><title>Stripe</title><path d="M0 0"/></svg>'


@pytest.fixture
def simple_icons(monkeypatch):
    answers = {"stripe": httpx.Response(200, content=STRIPE_SVG)}
    requested = []

    def get(url, timeout):
        slug = url.rsplit("/", 1)[-1]
        requested.append(slug)
        response = answers.get(slug, httpx.Response(404))
        response.request = httpx.Request("GET", url)
        return response

    monkeypatch.setattr(fetch_integration_icons.httpx, "get", get)
    return answers, requested


def fetch_icons(monkeypatch, slugs, *args):
    monkeypatch.setattr(fetch_integration_icons, "get_icon_slugs", lambda: set(slugs))
    call_command("fetch_integration_icons", *args)


class TestFetchIntegrationIcons:
    def test_stores_the_icon_and_serves_its_url(self, monkeypatch, static_root, simple_icons):
        fetch_icons(monkeypatch, {"stripe"})

        assert (static_root / "django_ai_sdk/integrations/icons/stripe.svg").read_bytes() == STRIPE_SVG
        assert get_icon_url("stripe").endswith("/django_ai_sdk/integrations/icons/stripe.svg")

    def test_a_missing_icon_leaves_no_logo(self, monkeypatch, static_root, simple_icons):
        fetch_icons(monkeypatch, {"nope"})

        assert get_icon_url("nope") == ""

    def test_an_unsafe_svg_is_not_stored(self, monkeypatch, static_root, simple_icons):
        answers, _ = simple_icons
        answers["stripe"] = httpx.Response(200, content=b'<svg onload="alert(1)"></svg>')

        fetch_icons(monkeypatch, {"stripe"})

        assert get_icon_url("stripe") == ""

    def test_a_stored_icon_is_kept_unless_forced(self, monkeypatch, static_root, simple_icons):
        _, requested = simple_icons
        fetch_icons(monkeypatch, {"stripe"})
        fetch_icons(monkeypatch, {"stripe"})
        assert requested == ["stripe"]

        fetch_icons(monkeypatch, {"stripe"}, "--force")
        assert requested == ["stripe", "stripe"]

    def test_finds_the_slugs_of_installed_integration_apps(self, monkeypatch):
        stripe = import_string("django_ai_sdk.integrations.stripe.apps.StripeConfig")
        weather = import_string("django_ai_sdk.integrations.weather.apps.WeatherConfig")
        configs = [
            config_class(config_class.name, import_string(f"{config_class.name}.apps"))
            for config_class in (stripe, weather)
        ]
        monkeypatch.setattr(fetch_integration_icons.apps, "get_app_configs", lambda: configs)

        assert fetch_integration_icons.get_icon_slugs() == {"stripe"}


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        (STRIPE_SVG, True),
        (b"<html></html>", False),
        (b"<svg><script>alert(1)</script></svg>", False),
        (b'<svg><a href="javascript:alert(1)"/></svg>', False),
        (b"<svg>" + b"0" * 100_000 + b"</svg>", False),
    ],
)
def test_is_safe_svg(content, expected):
    assert is_safe_svg(content) is expected


def test_an_icon_fetched_after_collectstatic_is_served_without_a_manifest_entry(
    monkeypatch, settings, static_root, simple_icons
):
    settings.DEBUG = False
    settings.STORAGES = {
        **settings.STORAGES,
        "staticfiles": {"BACKEND": "django.contrib.staticfiles.storage.ManifestStaticFilesStorage"},
    }
    (static_root / "staticfiles.json").write_text('{"paths": {}, "version": "1.1"}')

    fetch_icons(monkeypatch, {"stripe"})

    assert get_icon_url("stripe") == "/static/django_ai_sdk/integrations/icons/stripe.svg"

