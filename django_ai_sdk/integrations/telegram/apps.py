from __future__ import annotations

from importlib.util import find_spec

from django.core.exceptions import ImproperlyConfigured

from django_ai_sdk.integrations.apps import IntegrationAppConfig


class TelegramConfig(IntegrationAppConfig):
    default = True
    name = "django_ai_sdk.integrations.telegram"
    label = "django_ai_sdk_telegram"
    integration = "django_ai_sdk.integrations.telegram.integration.TelegramIntegration"

    def ready(self) -> None:
        if find_spec("telegramify_markdown") is None:
            raise ImproperlyConfigured(
                'Telegram needs the telegram extra: pip install "django-ai-sdk[telegram]"'
            )
        super().ready()
