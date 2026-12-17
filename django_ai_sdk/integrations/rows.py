from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar, Self

from asgiref.sync import sync_to_async
from django.db import IntegrityError, models
from django.db.models import Q

from django_ai_sdk.errors import NotFound, UserError
from django_ai_sdk.integrations.base import UserOwned, is_superuser
from django_ai_sdk.integrations.models import is_integration_name_taken
from django_ai_sdk.permissions import PermissionDenied
from django_ai_sdk.utils import is_signed_in, resolve_setting

if TYPE_CHECKING:
    from collections.abc import Mapping

    from django_ai_sdk.types import UserType


class UserOwnedQuerySet[R: models.Model](models.QuerySet[R]):
    def usable_by(self, user: UserType) -> Self:
        if not is_signed_in(user):
            return self.filter(owner=None)
        return self.filter(Q(owner=None) | Q(owner=user))


if TYPE_CHECKING:

    class UserOwnedManager[R: models.Model](models.Manager[R]):
        def get_queryset(self) -> UserOwnedQuerySet[R]: ...
        def usable_by(self, user: UserType) -> UserOwnedQuerySet[R]: ...

else:
    UserOwnedManager = models.Manager.from_queryset(UserOwnedQuerySet)


class UserOwnedModel(UserOwned, models.Model):
    objects: ClassVar[UserOwnedManager[Self]] = UserOwnedManager()

    class Meta:
        abstract = True

    def has_changed(self, *field_names: str) -> bool:
        """Whether any of field_names differs from the stored row; a new row has changed."""
        if self.pk is None:
            return True
        stored = type(self)._default_manager.filter(pk=self.pk).values(*field_names).first()
        return stored is None or any(stored[name] != getattr(self, name) for name in field_names)


class UserOwnedRowService[R: UserOwnedModel]:
    """Rows a user adds as their own integrations; only a superuser shares one."""

    model: type[R]

    secrets: ClassVar[Mapping[str, str]] = {}

    @classmethod
    def get_usable_rows(cls, user: UserType) -> UserOwnedQuerySet[R]:
        return cls.model.objects.usable_by(user)

    @classmethod
    async def list_for_user(cls, user: UserType) -> list[R]:
        """The rows user may use: their own and the shared ones."""
        return [row async for row in cls.get_usable_rows(user).order_by("name")]

    @classmethod
    async def get(cls, name: str, user: UserType) -> R:
        """The named row; NotFound if it doesn't exist or user may not use it."""
        row = await cls.get_usable_rows(user).filter(name=name).afirst()
        if row is None:
            raise NotFound(f"{cls.model._meta.verbose_name} {name!r} not found")
        return row

    @classmethod
    async def create(cls, data: Mapping[str, Any], user: UserType) -> R:
        """Add a row owned by user; only a superuser may share it."""
        if not is_signed_in(user):
            raise PermissionDenied(
                f"Only a signed-in user may add an {cls.model._meta.verbose_name}"
            )
        if not resolve_setting("AI_SDK_USER_MCP_SERVERS", True) and not is_superuser(user):
            raise PermissionDenied(f"Only a superuser may add an {cls.model._meta.verbose_name}")
        name = data["name"]
        if await sync_to_async(is_integration_name_taken)(name):
            raise UserError(f"{name!r} is already the name of another integration")
        row = cls.model(name=name, owner_id=user.pk)
        try:
            await cls.save_changes(row, data, user)
        except IntegrityError as exc:
            raise UserError(f"{name!r} is already the name of another integration") from exc
        return row

    @classmethod
    async def update(cls, name: str, data: Mapping[str, Any], user: UserType) -> R:
        """Change a row; a blank secret keeps the stored one."""
        row = await cls.get(name, user)
        if not row.is_manageable_by(user):
            raise PermissionDenied(f"Not permitted to manage {name!r}")
        await cls.save_changes(row, data, user)
        return row

    @classmethod
    async def delete(cls, name: str, user: UserType) -> None:
        """Delete a row: its owner, or a superuser for a shared one."""
        row = await cls.get(name, user)
        if not row.is_manageable_by(user):
            raise PermissionDenied(f"Not permitted to manage {name!r}")
        await row.adelete()

    @classmethod
    async def save_changes(cls, row: R, data: Mapping[str, Any], user: UserType) -> None:
        values: dict[str, Any] = {key: value for key, value in data.items() if key != "name"}
        shared = values.pop("shared", None)
        if shared is not None and shared != (row.owner_id is None):
            if not is_superuser(user):
                raise PermissionDenied("Only a superuser may change whether it is shared")
            row.owner_id = None if shared else user.pk
        for field_name, setter in cls.secrets.items():
            if secret := values.pop(field_name, ""):
                getattr(row, setter)(secret)
        for field_name, value in values.items():
            setattr(row, field_name, value)
        await row.asave()
