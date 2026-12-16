from __future__ import annotations

import dataclasses
import inspect
import uuid
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, Any, cast

from pydantic import ValidationError

from django_ai_sdk.logger import get_logger

if TYPE_CHECKING:
    from django.contrib.auth.base_user import AbstractBaseUser
    from django.contrib.auth.models import AnonymousUser

    from django_ai_sdk.artifacts.schemas import ArtifactSchema

logger = get_logger(__name__)

#: ``(tool arguments, tool result, thread id) -> artifact data``, or None for no
#: artifact this time. May be async.
ArtifactBuilder = Callable[
    [dict[str, Any], Any, str],
    "dict[str, Any] | BuiltArtifact | None | Awaitable[dict[str, Any] | BuiltArtifact | None]",
]


@dataclasses.dataclass(frozen=True)
class ArtifactFileContent:
    file_name: str
    content: bytes
    content_type: str
    id: uuid.UUID = dataclasses.field(default_factory=uuid.uuid4)


@dataclasses.dataclass(frozen=True)
class BuiltArtifact:
    data: dict[str, Any]
    files: tuple[ArtifactFileContent, ...] = ()


@dataclasses.dataclass(frozen=True)
class ToolArtifact:
    artifact: type[ArtifactSchema]
    build: ArtifactBuilder


async def build_artifact(
    spec: ToolArtifact,
    arguments: dict[str, Any],
    result: Any,
    thread_id: str,
    user: AbstractBaseUser | AnonymousUser | None = None,
) -> tuple[dict[str, Any], dict[str, Any]] | None:
    try:
        built = spec.build(arguments, result, thread_id)
        if inspect.isawaitable(built):
            built = cast("dict[str, Any] | BuiltArtifact | None", await built)
        if built is None:
            return None
        if not isinstance(built, BuiltArtifact):
            built = BuiltArtifact(built)
        payload = await spec.artifact.store(built.data, thread_id, user, files=built.files)
        return {key: value for key, value in payload.items() if key != "artifact_id"}, payload
    except (ValidationError, ValueError) as e:
        logger.warning("No %s after tool call: %s", spec.artifact.tool_name(), e)
        return None
