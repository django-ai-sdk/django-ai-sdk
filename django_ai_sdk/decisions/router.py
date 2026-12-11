from __future__ import annotations

from typing import Any

from haystack.components.routers import OpenAIDecisionsTextRouter

from django_ai_sdk.generators.base import build_kwargs, resolve_secret
from django_ai_sdk.utils import resolve_setting


def openai_decisions_router(
    labels: list[str] | dict[str, str | None], **kwargs: Any
) -> OpenAIDecisionsTextRouter:
    """An OpenAIDecisionsTextRouter keyed from DECISIONS_API_KEY/URL, else OPENAI_API_KEY/URL."""
    return OpenAIDecisionsTextRouter(
        labels,
        **build_kwargs(
            {
                "api_key": resolve_secret("DECISIONS_API_KEY") or resolve_secret("OPENAI_API_KEY"),
                "api_base_url": resolve_setting("DECISIONS_API_URL")
                or resolve_setting("OPENAI_API_URL"),
                "model": resolve_setting("DECISIONS_MODEL"),
            },
            kwargs,
        ),
    )
