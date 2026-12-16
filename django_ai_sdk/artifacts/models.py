from __future__ import annotations

import uuid
from functools import partial
from typing import TYPE_CHECKING, Any

from asgiref.sync import sync_to_async
from django.conf import settings
from django.core.files.base import ContentFile
from django.db import models, transaction
from django.urls import NoReverseMatch, reverse
from django.utils import timezone

from django_ai_sdk.conversation.models import Thread
from django_ai_sdk.files.common import get_sdk_storage
from django_ai_sdk.utils import resolve_setting

if TYPE_CHECKING:
    from collections.abc import Sequence

    from django_ai_sdk.artifacts.tool_artifacts import ArtifactFileContent


class Artifact(models.Model):
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    thread = models.ForeignKey(Thread, on_delete=models.CASCADE, related_name="artifacts")
    schema_name = models.CharField(max_length=255)
    artifact_type = models.CharField(max_length=50, default="data_table")
    data = models.JSONField()
    created_by = models.ForeignKey(
        str(settings.AUTH_USER_MODEL),
        null=True,
        blank=True,
        on_delete=models.SET_NULL,
        related_name="artifacts",
    )
    created_at = models.DateTimeField(default=timezone.now)
    updated_at = models.DateTimeField(auto_now=True)

    thread_id: str
    created_by_id: str | None

    class Meta:
        app_label = "django_ai_sdk"
        db_table = "django_ai_sdk_artifacts"
        ordering = ["created_at"]

    def __str__(self) -> str:
        return f"{self.schema_name} ({self.artifact_type}) in thread {self.thread_id}"


ARTIFACT_FILE_URL_NAME = "ai-sdk-thread-artifact-file"


def get_artifact_file_url(
    thread_id: str | uuid.UUID, artifact_id: str | uuid.UUID, file_id: str | uuid.UUID
) -> str:
    kwargs = {"thread_id": str(thread_id), "artifact_id": str(artifact_id), "file_id": str(file_id)}
    try:
        return reverse(
            resolve_setting("AI_SDK_ARTIFACT_FILE_URL", ARTIFACT_FILE_URL_NAME), kwargs=kwargs
        )
    except NoReverseMatch:
        return ""


def get_artifact_file_path(instance: ArtifactFile, filename: str) -> str:
    return f"{resolve_setting('AI_SDK_ARTIFACT_FILE_UPLOAD_TO', 'artifacts/files/')}{filename}"


class ArtifactFile(models.Model):
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    artifact = models.ForeignKey(Artifact, on_delete=models.CASCADE, related_name="files")
    file = models.FileField(upload_to=get_artifact_file_path, storage=get_sdk_storage)
    file_name = models.CharField(max_length=255)
    content_type = models.CharField(max_length=100)
    size = models.PositiveBigIntegerField(default=0)
    created_at = models.DateTimeField(default=timezone.now)

    artifact_id: uuid.UUID

    class Meta:
        app_label = "django_ai_sdk"
        db_table = "django_ai_sdk_artifact_files"
        ordering = ["created_at"]

    def __str__(self) -> str:
        return f"{self.file_name} of artifact {self.artifact_id}"


def delete_stored_file(sender: type[ArtifactFile], instance: ArtifactFile, **kwargs: Any) -> None:
    if name := instance.file.name:
        storage = instance.file.storage
        transaction.on_commit(partial(storage.delete, name), using=kwargs.get("using"))


async def asave_artifact(files: Sequence[ArtifactFileContent], **fields: Any) -> Artifact:
    artifact = await Artifact.objects.acreate(**fields)
    for item in files:
        artifact_file = ArtifactFile(
            id=item.id,
            artifact=artifact,
            file=ContentFile(item.content, name=item.file_name),
            file_name=item.file_name,
            content_type=item.content_type,
            size=len(item.content),
        )
        try:
            await artifact_file.asave(force_insert=True)
        except Exception:
            await sync_to_async(artifact_file.file.delete)(save=False)
            await artifact.adelete()
            raise
    return artifact
