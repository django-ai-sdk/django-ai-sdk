from __future__ import annotations

from django_ai_sdk.integrations.mcp.loader import MCPIntegration


class GitHubIntegration(MCPIntegration):
    name = "github"
    label = "GitHub"
    category = "development"
    description = "Work with GitHub repositories, issues and pull requests."
    homepage = "https://github.com"
    simple_icon = "github"
    url = "https://api.githubcopilot.com/mcp"
    auth = "token"
    default_tools = []
