from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from enum import StrEnum
from typing import TYPE_CHECKING, Any, TypeGuard

from cashews import Cache, CircuitBreakerOpen

from django_ai_sdk.errors import ErrorCode, UserError
from django_ai_sdk.integrations.icons import get_icon_url
from django_ai_sdk.logger import get_logger
from django_ai_sdk.permissions import Operation, PermissionDenied, PermissionDomain

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from django.contrib.auth.base_user import AbstractBaseUser
    from django.contrib.auth.models import AnonymousUser

    from django_ai_sdk.agents.base import Agent
    from django_ai_sdk.integrations.models import IntegrationAccount
    from django_ai_sdk.permissions import BasePermission

logger = get_logger(__name__)


class IntegrationNotConnectable(UserError):
    pass


class VendorRefusedConnection(UserError):
    code = ErrorCode.VENDOR_REFUSED


class IntegrationStatus(StrEnum):
    """ACTIVE/DEGRADED come from the circuit breaker; EXPIRED/DISCONNECTED from credentials."""

    ACTIVE = "active"
    DEGRADED = "degraded"
    EXPIRED = "expired"
    DISCONNECTED = "disconnected"


def is_superuser(user: AbstractBaseUser | AnonymousUser | None) -> TypeGuard[AbstractBaseUser]:
    return bool(user is not None and user.is_authenticated and getattr(user, "is_superuser", False))


class UserOwned:
    """No owner shares it with everyone and superusers manage it; an owner keeps it to themselves."""

    owner_id: int | None

    def is_usable_by(self, user: AbstractBaseUser | AnonymousUser | None) -> bool:
        return self.owner_id is None or self.is_owned_by(user)

    def is_manageable_by(self, user: AbstractBaseUser | AnonymousUser | None) -> bool:
        if self.owner_id is None:
            return is_superuser(user)
        return self.is_owned_by(user)

    def is_owned_by(self, user: AbstractBaseUser | AnonymousUser | None) -> bool:
        return user is not None and user.is_authenticated and self.owner_id == user.pk


class Integration(UserOwned, ABC):
    name: str = ""
    label: str = ""

    #: Prepended to every tool's description.
    hint: str = ""

    category: str = ""
    description: str = ""
    homepage: str = ""
    simple_icon: str = ""

    permissions: list[type[BasePermission] | BasePermission] = []
    domain: PermissionDomain = PermissionDomain.INTEGRATIONS

    supports_connect: bool = False
    supports_test: bool = True
    can_choose_tools: bool = False

    #: "oauth" (connect() returns a redirect_url), "api_key" (takes a `credential`) or None.
    connect_kind: str | None = None

    #: Why this integration can't run yet, or None.
    detail: str | None = None

    account: IntegrationAccount | None = None

    owner_id: int | None = None

    def secret(self, key: str, default: str = "") -> str:
        """The bound account's KEY, else AI_SDK_INTEGRATIONS[self.name][KEY], else ``default``."""
        value = self.get_config().get(key.upper())
        if value is None:
            return default
        if not isinstance(value, str):
            logger.warning(
                "AI_SDK_INTEGRATIONS[%r][%r] must be a string, got %s; treating it as unset",
                self.name,
                key.upper(),
                type(value).__name__,
            )
            return default
        return value or default

    def get_config(self) -> dict[str, Any]:
        from django_ai_sdk.integrations.config import get_integration_config

        config = get_integration_config(self.name)
        if self.account is None:
            return config
        return {**config, **self.account.get_secrets()}

    @abstractmethod
    async def get_tools(
        self,
        user: AbstractBaseUser | AnonymousUser | None = None,
        agent: Agent | None = None,
        thread_id: str = "",
    ) -> list[Any]: ...

    @abstractmethod
    async def get_status(
        self,
        user: AbstractBaseUser | AnonymousUser | None = None,
        agent: Agent | None = None,
    ) -> IntegrationStatus: ...

    @property
    def kind(self) -> str:
        return "api"

    @property
    def icon_url(self) -> str:
        return get_icon_url(self.simple_icon)

    async def get_tool_names(
        self, user: AbstractBaseUser | AnonymousUser | None = None
    ) -> list[str]:
        """Tool names for display; the default calls get_tools(), which may do I/O."""
        return [t.name for t in await self.get_tools(user)]

    async def get_available_tool_names(
        self, user: AbstractBaseUser | AnonymousUser | None = None
    ) -> list[str]:
        return []

    async def set_tools(
        self, user: AbstractBaseUser | AnonymousUser | None, tools: list[str]
    ) -> list[str]:
        raise UserError(f"The tools of {self.label or self.name} are managed by your admin")

    async def reconnect(self, user: AbstractBaseUser | AnonymousUser | None = None) -> None:
        """Reset this integration to a fresh state. No-op by default."""

    async def connect(
        self,
        user: AbstractBaseUser | AnonymousUser | None = None,
        *,
        request: Any = None,
        redirect_uri: str = "",
        return_url: str = "",
        credential: str | None = None,
    ) -> dict[str, Any]:
        """Raises IntegrationNotConnectable unless supports_connect; see `connect_kind`."""
        raise IntegrationNotConnectable(f"{self.name!r} does not support connect()")

    async def complete(
        self,
        user: AbstractBaseUser | AnonymousUser | None = None,
        *,
        request: Any,
        code: str,
        state: str,
    ) -> None:
        """Finish a connect() with the provider's code. Raises IntegrationNotConnectable."""
        raise IntegrationNotConnectable(f"{self.name!r} does not support complete()")

    async def disconnect(self, user: AbstractBaseUser | AnonymousUser | None = None) -> bool:
        """Drop any stored credential/connection for user. No-op default."""
        return False

    async def test(self, user: AbstractBaseUser | AnonymousUser | None = None) -> IntegrationStatus:
        """Force a fresh connection attempt and report the real outcome."""
        await self.reconnect(user)
        return await self.get_status(user)

    async def refresh(self, user: AbstractBaseUser | AnonymousUser | None = None) -> None:
        """Refresh credentials. No-op by default."""

    async def has_perms(
        self,
        user: AbstractBaseUser | AnonymousUser | None,
        operation: Operation = Operation.USE_INTEGRATION,
        *,
        raise_on_deny: bool = False,
    ) -> bool:
        from django_ai_sdk.permissions import get_integration_permissions
        from django_ai_sdk.permissions import has_perms as has_user_perms

        if not self.is_usable_by(user):
            if raise_on_deny:
                raise PermissionDenied(f"{self.name!r} belongs to another user")
            return False
        return await has_user_perms(
            user,
            operation,
            permissions=get_integration_permissions(self),
            raise_on_deny=raise_on_deny,
        )


CIRCUIT_BREAKER_ERROR_RATE = 50
CIRCUIT_BREAKER_MIN_CALLS = 3
CIRCUIT_BREAKER_PERIOD = 600


class ResilientCache:
    """Stale-while-revalidate cache with a per-key circuit breaker; each instance is isolated."""

    def __init__(
        self,
        *,
        ttl: float,
        timeout: float,
        cb_cooldown: float = 60,
        empty: Callable[[], Any] = list,
    ) -> None:
        self.ttl = ttl
        self.timeout = timeout
        self.empty = empty
        self.circuit_breaker_cooldown = cb_cooldown
        # cashews exposes no breaker state, so track it for status_for().
        self.last_attempt_ok: dict[str, bool] = {}
        self.open_breakers: set[str] = set()
        self.runners: dict[str, Callable[..., Awaitable[Any]]] = {}

    def get_runner(self, key: str) -> Callable[..., Awaitable[Any]]:
        if key in self.runners:
            return self.runners[key]
        cache = Cache()
        cache.setup("mem://")

        @cache.circuit_breaker(
            errors_rate=CIRCUIT_BREAKER_ERROR_RATE,
            period=CIRCUIT_BREAKER_PERIOD,
            ttl=self.circuit_breaker_cooldown,
            half_open_ttl=self.circuit_breaker_cooldown,
            min_calls=CIRCUIT_BREAKER_MIN_CALLS,
            key="cb:{key}",
        )
        @cache.early(ttl=self.ttl, early_ttl=self.ttl * 0.8, key="v:{key}")
        async def run(key: str, fetch: Callable[[], Awaitable[Any]]) -> Any:
            return await asyncio.wait_for(fetch(), timeout=self.timeout)

        self.runners[key] = run
        return run

    @staticmethod
    def normalize_key(key: Any) -> str:
        return str(key)

    async def get(self, key: Any, fetch: Callable[[], Awaitable[Any]]) -> Any:
        """Return the cached value for key; never raises, returns empty() on failure."""
        k = self.normalize_key(key)
        was_ok = self.last_attempt_ok.get(k)
        try:
            value = await self.get_runner(k)(k, fetch)
        except CircuitBreakerOpen:
            self.last_attempt_ok[k] = False
            if k not in self.open_breakers:
                self.open_breakers.add(k)
                logger.warning(
                    "Integration %r: circuit breaker just opened after repeated "
                    "failures — serving empty results until the %.0fs cooldown "
                    "elapses, then it will probe once and recover automatically.",
                    key,
                    self.circuit_breaker_cooldown,
                )
            return self.empty()
        except Exception as exc:
            logger.warning("Integration fetch failed/timed out for %r: %r", key, exc)
            logger.debug("Integration fetch failure for %r", key, exc_info=True)
            self.last_attempt_ok[k] = False
            self.open_breakers.discard(k)
            return self.empty()
        self.last_attempt_ok[k] = True
        if was_ok is False or k in self.open_breakers:
            logger.info("Integration %r: recovered — fetch succeeded again.", key)
        self.open_breakers.discard(k)
        return value

    def status_for(self, key: Any) -> IntegrationStatus:
        """Status from the last attempt for key; raises if get() never ran for it."""
        k = self.normalize_key(key)
        ok = self.last_attempt_ok.get(k)
        if ok is None:
            raise RuntimeError(
                f"status_for({key!r}) called before get({key!r}) ever ran for this "
                "cache — there's no attempt to report a status for. Call get() first "
                "(get_tools()/health_check for the built-in integrations already do)."
            )
        return IntegrationStatus.ACTIVE if ok else IntegrationStatus.DEGRADED

    async def invalidate(self, key: Any) -> None:
        """Drop key's cached value and reset its breaker, forcing a retry now."""
        k = self.normalize_key(key)
        self.runners.pop(k, None)
        self.last_attempt_ok.pop(k, None)
        self.open_breakers.discard(k)
