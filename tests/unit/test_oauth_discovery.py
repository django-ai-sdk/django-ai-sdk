import httpx2
import pytest

from django_ai_sdk.integrations.mcp import discovery

AUTH_SERVER_METADATA = {
    "issuer": "https://1.1.1.1",
    "authorization_endpoint": "https://1.1.1.1/authorize",
    "token_endpoint": "https://1.1.1.1/token",
    "registration_endpoint": "https://1.1.1.1/register",
    "response_types_supported": ["code"],
}


@pytest.fixture
def server_without_resource_metadata(monkeypatch):
    def respond(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/.well-known/oauth-authorization-server":
            return httpx2.Response(200, json=AUTH_SERVER_METADATA)
        if request.url.path.startswith("/.well-known/"):
            return httpx2.Response(404)
        return httpx2.Response(401, headers={"WWW-Authenticate": "Bearer"})

    real_client = httpx2.AsyncClient

    def client_with_mock_transport(**kwargs):
        return real_client(transport=httpx2.MockTransport(respond), **kwargs)

    monkeypatch.setattr(discovery.httpx2, "AsyncClient", client_with_mock_transport)


async def test_a_server_without_resource_metadata_uses_its_origin_as_authorization_server(
    server_without_resource_metadata,
):
    found = await discovery.discover("https://1.1.1.1/v1/mcp", use_cache=False)

    assert found == discovery.OAuthDiscovery(
        authorization_endpoint="https://1.1.1.1/authorize",
        token_endpoint="https://1.1.1.1/token",
        resource=None,
        registration_endpoint="https://1.1.1.1/register",
    )


@pytest.fixture
def server_without_any_metadata(monkeypatch):
    def respond(request: httpx2.Request) -> httpx2.Response:
        if request.url.path.startswith("/.well-known/"):
            return httpx2.Response(404)
        return httpx2.Response(401, headers={"WWW-Authenticate": "Bearer"})

    real_client = httpx2.AsyncClient

    def client_with_mock_transport(**kwargs):
        return real_client(transport=httpx2.MockTransport(respond), **kwargs)

    monkeypatch.setattr(discovery.httpx2, "AsyncClient", client_with_mock_transport)


async def test_a_server_without_any_metadata_uses_the_default_paths_on_its_origin(
    server_without_any_metadata,
):
    found = await discovery.discover("https://1.1.1.1/mcp", use_cache=False)

    assert found == discovery.OAuthDiscovery(
        authorization_endpoint="https://1.1.1.1/authorize",
        token_endpoint="https://1.1.1.1/token",
        resource=None,
        registration_endpoint="https://1.1.1.1/register",
    )
