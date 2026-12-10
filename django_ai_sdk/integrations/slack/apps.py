from __future__ import annotations

from importlib.util import find_spec

from django.core.exceptions import ImproperlyConfigured

from django_ai_sdk.integrations.apps import IntegrationAppConfig


class SlackConfig(IntegrationAppConfig):
    default = True
    name = "django_ai_sdk.integrations.slack"
    label = "django_ai_sdk_slack"
    integration = "django_ai_sdk.integrations.slack.integration.SlackIntegration"

    def ready(self) -> None:
        if find_spec("slack_sdk") is None or find_spec("aiohttp") is None:
            raise ImproperlyConfigured(
                'Slack needs the slack extra: pip install "django-ai-sdk[slack]"'
            )
        super().ready()
