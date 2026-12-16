from __future__ import annotations

from typing import Any

from haystack.components.generators.chat import OpenAIChatGenerator

from django_ai_sdk.generators.base import build_kwargs, resolve_secret
from django_ai_sdk.utils import resolve_setting

GROQ_API_URL = "https://api.groq.com/openai/v1"


def groq_chat(**kwargs: Any) -> OpenAIChatGenerator:
    """Groq chat generator (OpenAI-compatible) wired to Django settings."""
    return OpenAIChatGenerator(
        **build_kwargs(
            {
                "api_key": resolve_secret("GROQ_API_KEY"),
                "api_base_url": resolve_setting("GROQ_API_URL") or GROQ_API_URL,
            },
            kwargs,
        )
    )
