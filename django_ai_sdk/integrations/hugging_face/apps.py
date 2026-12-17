from __future__ import annotations

from django_ai_sdk.integrations.apps import IntegrationAppConfig


class HuggingFaceConfig(IntegrationAppConfig):
    default = True
    name = "django_ai_sdk.integrations.hugging_face"
    label = "django_ai_sdk_hugging_face"
    integration = "django_ai_sdk.integrations.hugging_face.integration.HuggingFaceIntegration"
