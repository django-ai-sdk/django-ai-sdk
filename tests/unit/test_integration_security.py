from __future__ import annotations

import socket

import pytest
from django_ai_sdk.errors import UserError
from django_ai_sdk.integrations.security import resolve_public_address


def answer_dns(monkeypatch, *addresses):
    def getaddrinfo(*args, **kwargs):
        return [
            (
                socket.AF_INET6 if ":" in address else socket.AF_INET,
                socket.SOCK_STREAM,
                6,
                "",
                (address, 0),
            )
            for address in addresses
        ]

    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)


class TestResolvePublicAddress:
    def test_a_dual_stack_host_is_reached_over_ipv4(self, monkeypatch):
        answer_dns(monkeypatch, "2606:2800:220:1:248:1893:25c8:1946", "93.184.216.34")

        assert resolve_public_address("https://api.example.com") == "93.184.216.34"

    def test_an_ipv6_only_host_is_reached_over_ipv6(self, monkeypatch):
        answer_dns(monkeypatch, "2606:2800:220:1:248:1893:25c8:1946")

        assert resolve_public_address("https://api.example.com") == (
            "2606:2800:220:1:248:1893:25c8:1946"
        )

    @pytest.mark.parametrize(
        "addresses",
        [
            ("93.184.216.34", "10.0.0.5"),
            ("2606:2800:220:1:248:1893:25c8:1946", "93.184.216.34", "::1"),
            ("fd00::1", "93.184.216.34"),
        ],
    )
    def test_any_private_address_refuses_the_host(self, monkeypatch, addresses):
        answer_dns(monkeypatch, *addresses)

        with pytest.raises(UserError, match="non-public"):
            resolve_public_address("https://api.example.com")
