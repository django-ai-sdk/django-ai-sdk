from __future__ import annotations

from typing import TYPE_CHECKING

import httpx
from django.apps import apps
from django.contrib.staticfiles.storage import staticfiles_storage
from django.core.files.base import ContentFile
from django.core.management.base import BaseCommand
from django.utils.module_loading import import_string

from django_ai_sdk.integrations.apps import IntegrationAppConfig
from django_ai_sdk.integrations.icons import (
    SIMPLE_ICONS_URL,
    get_icon_path,
    get_icon_url,
    is_safe_svg,
)

if TYPE_CHECKING:
    from argparse import ArgumentParser


def get_icon_slugs() -> set[str]:
    return {
        import_string(config.integration).simple_icon
        for config in apps.get_app_configs()
        if isinstance(config, IntegrationAppConfig) and config.integration
    } - {""}


class Command(BaseCommand):
    help = "Download the Simple Icons logo of each installed integration into STATIC_ROOT."

    def add_arguments(self, parser: ArgumentParser) -> None:
        parser.add_argument(
            "--force", action="store_true", help="Download icons that are already stored."
        )

    def handle(self, *args: str, **options: object) -> None:
        for slug in sorted(get_icon_slugs()):
            path = get_icon_path(slug)
            if staticfiles_storage.exists(path) and not options["force"]:
                continue
            try:
                response = httpx.get(f"{SIMPLE_ICONS_URL}{slug}", timeout=10)
                response.raise_for_status()
            except httpx.HTTPError as error:
                self.stderr.write(f"{slug}: not fetched ({error}), shown without a logo")
                continue
            if not is_safe_svg(response.content):
                self.stderr.write(f"{slug}: not an SVG we serve, shown without a logo")
                continue
            staticfiles_storage.delete(path)
            staticfiles_storage.save(path, ContentFile(response.content))
            self.stdout.write(f"{slug}: {path}")
        get_icon_url.cache_clear()
