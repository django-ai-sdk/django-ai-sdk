from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING, Annotated, Literal, cast

from pydantic import BaseModel, Field, SecretStr, model_validator

if TYPE_CHECKING:
    from django_ai_sdk.integrations.mcp.models import MCPServerConfig
    from django_ai_sdk.types import UserType

MCPServerAuth = Literal["static", "token", "oauth"]


class StaticMCPIntegrationConfig(BaseModel):
    type: Literal["static"] = "static"
    url: str
    label: str = ""
    hint: str = ""
    tools: list[str] = []


class TokenMCPIntegrationConfig(BaseModel):
    type: Literal["token"] = "token"
    url: str
    label: str = ""
    hint: str = ""
    token: SecretStr
    tools: list[str] = []
    per_user: bool = False

    @model_validator(mode="after")
    def validate_token(self) -> TokenMCPIntegrationConfig:
        if not self.per_user and not self.token.get_secret_value():
            raise ValueError("token must not be empty for TokenMCPIntegrationConfig")
        return self


class OAuthMCPIntegrationConfig(BaseModel):
    type: Literal["oauth"] = "oauth"
    url: str
    label: str = ""
    hint: str = ""
    client_id: str = ""
    client_secret: SecretStr = SecretStr("")
    scope: str = ""
    oauth_discovery_url: str = ""
    authorization_endpoint: str = ""
    token_endpoint: str = ""
    tools: list[str] = []

    @model_validator(mode="after")
    def validate_endpoints(self) -> OAuthMCPIntegrationConfig:
        has_auth = bool(self.authorization_endpoint)
        has_token = bool(self.token_endpoint)
        if has_auth != has_token:
            raise ValueError(
                "authorization_endpoint and token_endpoint must both be set or both be empty"
            )
        return self


MCPIntegrationConfig = Annotated[
    StaticMCPIntegrationConfig | TokenMCPIntegrationConfig | OAuthMCPIntegrationConfig,
    Field(discriminator="type"),
]


class MCPServerOut(BaseModel):
    """One MCP server row; never carries its token or client secret."""

    name: str
    label: str
    hint: str
    url: str
    auth: MCPServerAuth
    scope: str
    client_id: str
    tools: list[str]
    enabled: bool
    shared: bool
    can_manage: bool
    has_token: bool
    has_client_secret: bool
    created_at: datetime
    updated_at: datetime

    @classmethod
    def from_server(cls, server: MCPServerConfig, user: UserType) -> MCPServerOut:
        return cls(
            name=server.name,
            label=server.label,
            hint=server.hint,
            url=server.url,
            auth=cast("MCPServerAuth", server.auth),
            scope=server.scope,
            client_id=server.client_id,
            tools=list(server.tools or []),
            enabled=server.enabled,
            shared=server.owner_id is None,
            can_manage=server.is_manageable_by(user),
            has_token=bool(server.token),
            has_client_secret=bool(server.client_secret),
            created_at=server.created_at,
            updated_at=server.updated_at,
        )


class MCPServerUpdateIn(BaseModel):
    label: str = Field(default="", max_length=200)
    hint: str = ""
    url: str = Field(default="", pattern=r"^https?://", max_length=200)
    auth: MCPServerAuth = "static"
    token: str = ""
    client_id: str = Field(default="", max_length=500)
    client_secret: str = ""
    scope: str = Field(default="", max_length=500)
    tools: list[str] = []
    enabled: bool = True
    shared: bool = False


class MCPServerCreateIn(MCPServerUpdateIn):
    name: str = Field(pattern=r"^[-a-zA-Z0-9_]+$", max_length=50)
    url: str = Field(pattern=r"^https?://", max_length=200)
