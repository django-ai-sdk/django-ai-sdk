from __future__ import annotations

from django_ai_sdk.integrations.mcp.loader import MCPIntegration


class CloudinaryIntegration(MCPIntegration):
    name = "cloudinary"
    label = "Cloudinary"
    category = "design"
    description = "Upload, search and transform images and videos in Cloudinary."
    homepage = "https://cloudinary.com"
    icon = "django_ai_sdk/integrations/cloudinary/icon.png"
    url = "https://asset-management.mcp.cloudinary.com/mcp"
    auth = "oauth"
    default_tools = []
