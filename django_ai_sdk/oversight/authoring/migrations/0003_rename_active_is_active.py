from __future__ import annotations

from django.db import migrations


class Migration(migrations.Migration):
    dependencies = [
        ("django_ai_sdk_oversight_authoring", "0002_flatten_options"),
    ]

    operations = [
        migrations.RenameField(
            model_name="authoredpolicy",
            old_name="active",
            new_name="is_active",
        ),
    ]
