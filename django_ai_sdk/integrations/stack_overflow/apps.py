from __future__ import annotations

from django_ai_sdk.integrations.apps import IntegrationAppConfig


class StackOverflowConfig(IntegrationAppConfig):
    default = True
    name = "django_ai_sdk.integrations.stack_overflow"
    label = "django_ai_sdk_stack_overflow"
    integration = "django_ai_sdk.integrations.stack_overflow.integration.StackOverflowIntegration"
