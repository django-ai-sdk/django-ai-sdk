from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING, Literal, cast

from pydantic import BaseModel, Field

from django_ai_sdk.errors import UserError
from django_ai_sdk.integrations.openapi.spec import operations, parse

if TYPE_CHECKING:
    from django_ai_sdk.integrations.openapi.models import OpenAPIIntegrationConfig
    from django_ai_sdk.types import UserType

KeyLocation = Literal["header", "query"]


class OpenAPIOperationOut(BaseModel):
    id: str
    tool_name: str
    description: str

    @classmethod
    def from_spec(cls, spec: str) -> list[OpenAPIOperationOut]:
        """Every operation of spec; raises UserError when it isn't one."""
        return [
            cls(id=op.id, tool_name=op.tool_name, description=op.description)
            for op in operations(parse(spec))
        ]


class OpenAPIIntegrationOut(BaseModel):
    """One OpenAPI integration row; never carries its key."""

    name: str
    label: str
    hint: str
    base_url: str
    operations: list[str]
    key_location: KeyLocation
    key_name: str
    key_prefix: str
    enabled: bool
    shared: bool
    can_manage: bool
    has_key: bool
    #: Every operation of the stored spec, to choose `operations` from.
    spec_operations: list[OpenAPIOperationOut]
    created_at: datetime
    updated_at: datetime

    @classmethod
    def from_config(cls, config: OpenAPIIntegrationConfig, user: UserType) -> OpenAPIIntegrationOut:
        try:
            spec_operations = OpenAPIOperationOut.from_spec(config.spec)
        except UserError:
            spec_operations = []
        return cls(
            name=config.name,
            label=config.label,
            hint=config.hint,
            base_url=config.base_url,
            operations=list(config.operations or []),
            key_location=cast("KeyLocation", config.key_location),
            key_name=config.key_name,
            key_prefix=config.key_prefix,
            enabled=config.enabled,
            shared=config.owner_id is None,
            can_manage=config.is_manageable_by(user),
            has_key=bool(config.key),
            spec_operations=spec_operations,
            created_at=config.created_at,
            updated_at=config.updated_at,
        )


class OpenAPIIntegrationUpdateIn(BaseModel):
    label: str = Field(default="", max_length=200)
    hint: str = ""
    spec: str = ""
    base_url: str = Field(default="", max_length=200)
    operations: list[str] = []
    key_location: KeyLocation = "header"
    key_name: str = Field(default="Authorization", min_length=1, max_length=100)
    key_prefix: str = Field(default="Bearer ", max_length=50)
    key: str = ""
    enabled: bool = True
    shared: bool = False


class OpenAPIIntegrationCreateIn(OpenAPIIntegrationUpdateIn):
    name: str = Field(pattern=r"^[-a-zA-Z0-9_]+$", max_length=50)
    spec: str = Field(min_length=1)


class OpenAPISpecIn(BaseModel):
    spec: str = Field(min_length=1)
