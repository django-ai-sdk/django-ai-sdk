from __future__ import annotations

from django_ai_sdk.integrations.apps import IntegrationAppConfig


class AWSKnowledgeConfig(IntegrationAppConfig):
    default = True
    name = "django_ai_sdk.integrations.aws_knowledge"
    label = "django_ai_sdk_aws_knowledge"
    integration = "django_ai_sdk.integrations.aws_knowledge.integration.AWSKnowledgeIntegration"
