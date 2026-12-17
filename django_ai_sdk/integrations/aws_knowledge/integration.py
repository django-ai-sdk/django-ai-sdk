from __future__ import annotations

from django_ai_sdk.integrations.mcp.loader import MCPIntegration


class AWSKnowledgeIntegration(MCPIntegration):
    name = "aws_knowledge"
    label = "AWS Knowledge"
    category = "development"
    description = "Search AWS documentation, API references and guidance."
    homepage = "https://aws.github.io/"
    icon = "django_ai_sdk/integrations/aws_knowledge/icon.png"
    url = "https://knowledge-mcp.global.api.aws"
    auth = "static"
    default_tools = []
