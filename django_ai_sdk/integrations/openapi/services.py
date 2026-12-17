from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

from django_ai_sdk.integrations.openapi.models import OpenAPIIntegrationConfig
from django_ai_sdk.integrations.openapi.schemas import OpenAPIOperationOut
from django_ai_sdk.integrations.openapi.spec import get_operations, parse_spec
from django_ai_sdk.integrations.rows import UserOwnedRowService
from django_ai_sdk.permissions import PermissionDenied
from django_ai_sdk.utils import is_signed_in

if TYPE_CHECKING:
    from django_ai_sdk.types import UserType


class OpenAPIIntegrationService(UserOwnedRowService[OpenAPIIntegrationConfig]):
    model = OpenAPIIntegrationConfig
    secrets = {"key": "set_key"}

    @classmethod
    async def preview(cls, spec: str, user: UserType) -> list[OpenAPIOperationOut]:
        """The operations of spec, to choose from before saving it."""
        if not is_signed_in(user):
            raise PermissionDenied("Only a signed-in user may read a spec")
        operations = await asyncio.to_thread(lambda: get_operations(parse_spec(spec)))
        return OpenAPIOperationOut.from_operations(operations)
