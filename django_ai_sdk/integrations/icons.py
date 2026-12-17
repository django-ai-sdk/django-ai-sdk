from __future__ import annotations

import functools
import re
from urllib.parse import urljoin

from django.conf import settings
from django.contrib.staticfiles.storage import staticfiles_storage
from django.core.exceptions import ImproperlyConfigured

SIMPLE_ICONS_URL = "https://cdn.simpleicons.org/"

ICONS_DIR = "django_ai_sdk/integrations/icons"

MAX_ICON_BYTES = 100_000

UNSAFE_SVG_PATTERN = re.compile(r"<script|<foreignobject|javascript:|\son\w+\s*=", re.IGNORECASE)


def get_icon_path(slug: str) -> str:
    return f"{ICONS_DIR}/{slug}.svg"


def is_safe_svg(content: bytes) -> bool:
    text = content.decode("utf-8", errors="replace")
    return (
        len(content) <= MAX_ICON_BYTES
        and text.lstrip().startswith("<svg")
        and not UNSAFE_SVG_PATTERN.search(text)
    )


@functools.cache
def get_icon_url(slug: str) -> str:
    if not slug:
        return ""
    path = get_icon_path(slug)
    try:
        if not staticfiles_storage.exists(path):
            return ""
    except ImproperlyConfigured:
        return ""
    try:
        return staticfiles_storage.url(path)
    except ValueError:
        return urljoin(settings.STATIC_URL or "/", path)
