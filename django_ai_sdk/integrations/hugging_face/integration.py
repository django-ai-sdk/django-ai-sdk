from __future__ import annotations

from django_ai_sdk.integrations.mcp.loader import MCPIntegration


class HuggingFaceIntegration(MCPIntegration):
    name = "hugging_face"
    label = "Hugging Face"
    category = "development"
    description = "Search Hugging Face models, datasets, Spaces and papers."
    homepage = "https://huggingface.co"
    simple_icon = "huggingface"
    url = "https://hf.co/mcp"
    auth = "static"
    default_tools = []
