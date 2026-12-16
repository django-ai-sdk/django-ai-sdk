from __future__ import annotations

from django.db import migrations, models


class Migration(migrations.Migration):
    dependencies = [
        ("django_ai_sdk", "0009_agentsettings_subagents"),
    ]

    operations = [
        migrations.AddField(
            model_name="agentsettings",
            name="hidden",
            field=models.BooleanField(default=False),
        ),
    ]
