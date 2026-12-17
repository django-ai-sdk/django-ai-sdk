import socket

import pytest


@pytest.fixture
def users(django_user_model):
    from tests.factories.db import MANAGE_WORKFLOWS, grant

    return (
        grant(django_user_model.objects.create(email="owner@example.com"), MANAGE_WORKFLOWS),
        django_user_model.objects.create(email="stranger@example.com"),
        django_user_model.objects.create(email="staff@example.com", is_staff=True),
    )


@pytest.fixture
def public_dns(monkeypatch):
    """Every hostname resolves to one public address."""
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda *args, **kwargs: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 0))],
    )
