from __future__ import annotations

import json
import socket

import pytest
from django_ai_sdk.integrations.icons import get_icon_url


@pytest.fixture
def users(django_user_model):
    from tests.factories.db import MANAGE_WORKFLOWS, grant

    return (
        grant(django_user_model.objects.create(email="owner@example.com"), MANAGE_WORKFLOWS),
        django_user_model.objects.create(email="stranger@example.com"),
        django_user_model.objects.create(email="staff@example.com", is_staff=True),
    )


@pytest.fixture
def owner(django_user_model):
    return django_user_model.objects.create(email="owner@example.com")


@pytest.fixture
def stranger(django_user_model):
    return django_user_model.objects.create(email="stranger@example.com")


@pytest.fixture
def admin(django_user_model):
    return django_user_model.objects.create(email="admin@example.com", is_superuser=True)


@pytest.fixture
def public_dns(monkeypatch):
    """Every hostname resolves to one public address."""
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda *args, **kwargs: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 0))],
    )


def send(client, method, url, payload=None):
    return getattr(client, method)(url, json.dumps(payload or {}), content_type="application/json")


def names(response):
    assert response.status_code == 200, response.content
    return {item["name"] for item in response.json()}


@pytest.fixture
def static_root(settings, tmp_path):
    settings.STATIC_ROOT = tmp_path
    settings.STATIC_URL = "/static/"
    settings.STORAGES = {
        **settings.STORAGES,
        "staticfiles": {"BACKEND": "django.contrib.staticfiles.storage.StaticFilesStorage"},
    }
    get_icon_url.cache_clear()
    yield tmp_path
    get_icon_url.cache_clear()
