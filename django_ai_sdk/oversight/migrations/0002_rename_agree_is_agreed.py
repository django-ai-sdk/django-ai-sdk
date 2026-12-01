from __future__ import annotations

from django.db import migrations


class Migration(migrations.Migration):
    dependencies = [
        ("django_ai_sdk_oversight", "0001_initial"),
    ]

    operations = [
        migrations.RenameField(
            model_name="reviewitem",
            old_name="agree",
            new_name="is_agreed",
        ),
    ]
