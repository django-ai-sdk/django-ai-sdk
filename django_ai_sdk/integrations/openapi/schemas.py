from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING

from pydantic import BaseModel, Field

from django_ai_sdk.errors import UserError
from django_ai_sdk.integrations.openapi.spec import (
    MAX_SPEC_LENGTH,
    Operation,
    OperationSummary,
    get_operation_summaries,
    parse_spec,
)

if TYPE_CHECKING:
    from collections.abc import Iterable

    from django_ai_sdk.integrations.openapi.models import OpenAPIIntegrationConfig
    from django_ai_sdk.types import UserType


class OpenAPIOperationOut(BaseModel):
    id: str
    tool_name: str
    description: str

    @classmethod
    def from_operations(
        cls, operations: Iterable[Operation | OperationSummary]
    ) -> list[OpenAPIOperationOut]:
        return [
            cls(
                id=operation.id,
                tool_name=operation.tool_name,
                description=operation.description,
            )
            for operation in operations
        ]


class OpenAPIIntegrationOut(BaseModel):
    """One OpenAPI integration row; never carries its key."""

    name: str
    label: str
    hint: str
    base_url: str
    operations: list[str]
    enabled: bool
    shared: bool
    can_manage: bool
    has_key: bool
    spec_operations: list[OpenAPIOperationOut]
    created_at: datetime
    updated_at: datetime

    @classmethod
    def from_config(cls, config: OpenAPIIntegrationConfig, user: UserType) -> OpenAPIIntegrationOut:
        try:
            spec_operations = OpenAPIOperationOut.from_operations(
                get_operation_summaries(parse_spec(config.spec))
            )
        except UserError:
            spec_operations = []
        return cls(
            name=config.name,
            label=config.label,
            hint=config.hint,
            base_url=config.base_url,
            operations=list(config.operations or []),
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
    spec: str = Field(default="", max_length=MAX_SPEC_LENGTH)
    base_url: str = Field(default="", max_length=200)
    operations: list[str] = []
    key: str = ""
    enabled: bool = True
    shared: bool = False


class OpenAPIIntegrationCreateIn(OpenAPIIntegrationUpdateIn):
    name: str = Field(pattern=r"^[-a-zA-Z0-9_]+$", max_length=50)
    spec: str = Field(min_length=1, max_length=MAX_SPEC_LENGTH)


class OpenAPISpecIn(BaseModel):
    spec: str = Field(min_length=1, max_length=MAX_SPEC_LENGTH)
