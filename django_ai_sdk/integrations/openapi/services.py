from __future__ import annotations

from typing import TYPE_CHECKING, Required, TypedDict

from asgiref.sync import async_to_sync

from django_ai_sdk.integrations.openapi.models import OpenAPIIntegrationConfig
from django_ai_sdk.integrations.openapi.schemas import OpenAPIOperationOut
from django_ai_sdk.integrations.rows import UserOwnedRowService
from django_ai_sdk.permissions import PermissionDenied
from django_ai_sdk.utils import is_signed_in

if TYPE_CHECKING:
    from django_ai_sdk.integrations.openapi.schemas import KeyLocation
    from django_ai_sdk.types import UserType


class OpenAPIIntegrationUpdateData(TypedDict, total=False):
    label: str
    hint: str
    spec: str
    base_url: str
    operations: list[str]
    key_location: KeyLocation
    key_name: str
    key_prefix: str
    key: str
    enabled: bool
    shared: bool


class OpenAPIIntegrationCreateData(OpenAPIIntegrationUpdateData, total=False):
    name: Required[str]


class OpenAPIIntegrationService(UserOwnedRowService[OpenAPIIntegrationConfig]):
    model = OpenAPIIntegrationConfig
    secrets = {"key": "set_key"}

    @classmethod
    async def preview(cls, spec: str, user: UserType) -> list[OpenAPIOperationOut]:
        """The operations of spec, to choose from before saving it."""
        if not is_signed_in(user):
            raise PermissionDenied("Only a signed-in user may read a spec")
        return OpenAPIOperationOut.from_spec(spec)


list_openapi_integrations = async_to_sync(OpenAPIIntegrationService.list_for_user)
get_openapi_integration = async_to_sync(OpenAPIIntegrationService.get)
create_openapi_integration = async_to_sync(OpenAPIIntegrationService.create)
update_openapi_integration = async_to_sync(OpenAPIIntegrationService.update)
delete_openapi_integration = async_to_sync(OpenAPIIntegrationService.delete)
preview_openapi_spec = async_to_sync(OpenAPIIntegrationService.preview)
