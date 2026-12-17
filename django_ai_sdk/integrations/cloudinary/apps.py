from __future__ import annotations

from django_ai_sdk.integrations.apps import IntegrationAppConfig


class CloudinaryConfig(IntegrationAppConfig):
    default = True
    name = "django_ai_sdk.integrations.cloudinary"
    label = "django_ai_sdk_cloudinary"
    integration = "django_ai_sdk.integrations.cloudinary.integration.CloudinaryIntegration"
