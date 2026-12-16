from __future__ import annotations

from django.db import migrations, models


class Migration(migrations.Migration):
    dependencies = [
        ("django_ai_sdk", "0010_agentsettings_hidden"),
    ]

    operations = [
        migrations.AddField(
            model_name="agentsettings",
            name="oversight_policy",
            field=models.CharField(
                blank=True,
                default="",
                help_text="The oversight policy this agent runs; empty uses DEFAULT_POLICY.",
                max_length=100,
            ),
        ),
    ]
