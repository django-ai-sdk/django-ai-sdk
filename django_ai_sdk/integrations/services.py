from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

from asgiref.sync import async_to_sync
from django.urls import NoReverseMatch, reverse

from django_ai_sdk.integrations.base import IntegrationNotConnectable, IntegrationStatus
from django_ai_sdk.integrations.registry import get_all_integrations, get_integrations
from django_ai_sdk.integrations.schemas import IntegrationOut
from django_ai_sdk.logger import get_logger
from django_ai_sdk.permissions import Operation, PermissionDenied

if TYPE_CHECKING:
    from django.contrib.auth.base_user import AbstractBaseUser
    from django.contrib.auth.models import AnonymousUser
    from django.http import HttpRequest

    from django_ai_sdk.integrations.base import Integration

logger = get_logger(__name__)


async def get_status_and_tools(
    name: str,
    integration: Integration,
    user: AbstractBaseUser | AnonymousUser | None,
) -> tuple[IntegrationStatus, list[str]]:
    try:
        status = await integration.get_status(user)
        tool_names = await integration.get_tool_names(user)
    except Exception:
        logger.exception("Failed to get status for integration %r", name)
        return IntegrationStatus.DEGRADED, []
    return status, tool_names


class IntegrationService:
    @classmethod
    async def get(cls, name: str) -> Integration | None:
        """Return the named integration, or None if it isn't configured."""
        return (await get_integrations([name])).get(name)

    @classmethod
    async def list_for_user(
        cls, user: AbstractBaseUser | AnonymousUser | None
    ) -> list[IntegrationOut]:
        """Every integration user may use, with live status, fetched concurrently."""
        integrations = await get_all_integrations()

        async def _row(name: str, integration: Integration) -> IntegrationOut | None:
            if not await integration.has_perms(user, Operation.USE_INTEGRATION):
                return None
            status, tool_names = await get_status_and_tools(name, integration, user)
            available_tool_names = (
                await integration.get_available_tool_names(user)
                if integration.can_choose_tools and status == IntegrationStatus.ACTIVE
                else []
            )
            return IntegrationOut(
                name=name,
                label=integration.label,
                hint=integration.hint,
                kind=integration.kind,
                status=status,
                supports_connect=integration.supports_connect,
                supports_test=integration.supports_test,
                connect_kind=integration.connect_kind,
                detail=integration.detail,
                connected=status == IntegrationStatus.ACTIVE,
                tool_names=tool_names,
                can_choose_tools=integration.can_choose_tools,
                available_tool_names=available_tool_names,
                category=integration.category,
                description=integration.description,
                homepage=integration.homepage,
                icon_url=integration.icon_url,
            )

        rows = await asyncio.gather(
            *(_row(name, integration) for name, integration in integrations.items())
        )
        return [row for row in rows if row is not None]

    @classmethod
    async def connect(
        cls,
        name: str,
        user: AbstractBaseUser | AnonymousUser | None,
        *,
        request: HttpRequest,
        redirect_uri: str,
        return_url: str = "",
        credential: str | None = None,
    ) -> dict[str, Any] | None:
        """None if unknown; raises PermissionDenied or IntegrationNotConnectable."""
        integration = await cls.get(name)
        if integration is None:
            return None
        if not await integration.has_perms(user, Operation.MANAGE_INTEGRATION):
            raise PermissionDenied(f"Not permitted to manage {name!r}")
        if credential is not None and integration.connect_kind != "api_key":
            raise IntegrationNotConnectable(f"{name!r} does not take a key")
        return await integration.connect(
            user,
            request=request,
            redirect_uri=redirect_uri,
            return_url=return_url,
            credential=credential,
        )

    @classmethod
    async def set_tools(
        cls, name: str, user: AbstractBaseUser | AnonymousUser | None, tools: list[str]
    ) -> list[str] | None:
        integration = await cls.get(name)
        if integration is None:
            return None
        if not await integration.has_perms(user, Operation.MANAGE_INTEGRATION):
            raise PermissionDenied(f"Not permitted to manage {name!r}")
        return await integration.set_tools(user, tools)

    @classmethod
    async def complete(
        cls,
        name: str,
        user: AbstractBaseUser | AnonymousUser | None,
        *,
        request: HttpRequest,
        code: str,
        state: str,
    ) -> IntegrationStatus | None:
        """Finish a connect begun in this session; None if unknown, raises if forbidden."""
        integration = await cls.get(name)
        if integration is None:
            return None
        if not await integration.has_perms(user, Operation.MANAGE_INTEGRATION):
            raise PermissionDenied(f"Not permitted to manage {name!r}")
        await integration.complete(user, request=request, code=code, state=state)
        return await integration.get_status(user)

    @classmethod
    async def disconnect(
        cls, name: str, user: AbstractBaseUser | AnonymousUser | None
    ) -> bool | None:
        """Drop user's stored connection for name. None if unknown, raises if forbidden."""
        integration = await cls.get(name)
        if integration is None:
            return None
        if not await integration.has_perms(user, Operation.MANAGE_INTEGRATION):
            raise PermissionDenied(f"Not permitted to manage {name!r}")
        return await integration.disconnect(user)

    @classmethod
    async def reconnect(
        cls, name: str, user: AbstractBaseUser | AnonymousUser | None
    ) -> IntegrationStatus | None:
        """Force a fresh connection attempt for name and return the real outcome."""
        integration = await cls.get(name)
        if integration is None:
            return None
        if not await integration.has_perms(user, Operation.USE_INTEGRATION):
            raise PermissionDenied(f"Not permitted to use {name!r}")
        return await integration.test(user)


def get_oauth_callback_url(request: HttpRequest, name: str) -> str:
    """The OAuth callback URL for name; empty without the MCP app's urls."""
    try:
        path = reverse("integrations_mcp:oauth-callback", kwargs={"server_name": name})
    except NoReverseMatch:
        return ""
    return request.build_absolute_uri(path)


list_integrations_for_user = async_to_sync(IntegrationService.list_for_user)
connect_integration = async_to_sync(IntegrationService.connect)
set_integration_tools = async_to_sync(IntegrationService.set_tools)
complete_integration = async_to_sync(IntegrationService.complete)
disconnect_integration = async_to_sync(IntegrationService.disconnect)
reconnect_integration = async_to_sync(IntegrationService.reconnect)

__all__ = ["IntegrationNotConnectable", "IntegrationService"]
