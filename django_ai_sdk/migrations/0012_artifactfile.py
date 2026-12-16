from __future__ import annotations

import uuid

import django.db.models.deletion
import django.utils.timezone
from django.db import migrations, models

import django_ai_sdk.artifacts.models
import django_ai_sdk.files.common


class Migration(migrations.Migration):
    dependencies = [
        ("django_ai_sdk", "0011_agentsettings_oversight_policy"),
    ]

    operations = [
        migrations.CreateModel(
            name="ArtifactFile",
            fields=[
                (
                    "id",
                    models.UUIDField(
                        default=uuid.uuid4, editable=False, primary_key=True, serialize=False
                    ),
                ),
                (
                    "file",
                    models.FileField(
                        storage=django_ai_sdk.files.common.get_sdk_storage,
                        upload_to=django_ai_sdk.artifacts.models.get_artifact_file_path,
                    ),
                ),
                ("file_name", models.CharField(max_length=255)),
                ("content_type", models.CharField(max_length=100)),
                ("size", models.PositiveBigIntegerField(default=0)),
                ("created_at", models.DateTimeField(default=django.utils.timezone.now)),
                (
                    "artifact",
                    models.ForeignKey(
                        on_delete=django.db.models.deletion.CASCADE,
                        related_name="files",
                        to="django_ai_sdk.artifact",
                    ),
                ),
            ],
            options={
                "db_table": "django_ai_sdk_artifact_files",
                "ordering": ["created_at"],
            },
        ),
    ]
