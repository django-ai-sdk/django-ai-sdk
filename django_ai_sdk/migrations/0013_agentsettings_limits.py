from __future__ import annotations

from django.db import migrations, models


class Migration(migrations.Migration):
    dependencies = [
        ("django_ai_sdk", "0012_artifactfile"),
    ]

    operations = [
        migrations.AddField(
            model_name="agentsettings",
            name="backup_answer",
            field=models.BooleanField(default=False),
        ),
        migrations.AddField(
            model_name="agentsettings",
            name="compaction",
            field=models.BooleanField(
                blank=True,
                help_text="Compact long chats; empty follows AI_SDK_COMPACTION.",
                null=True,
            ),
        ),
        migrations.AddField(
            model_name="agentsettings",
            name="max_total_tokens",
            field=models.PositiveIntegerField(blank=True, null=True),
        ),
        migrations.AddField(
            model_name="agentsettings",
            name="remind_within_steps",
            field=models.PositiveSmallIntegerField(blank=True, null=True),
        ),
    ]
