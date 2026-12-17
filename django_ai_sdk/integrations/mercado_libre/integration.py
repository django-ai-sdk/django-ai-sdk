from __future__ import annotations

from django_ai_sdk.integrations.mcp.loader import MCPIntegration


class MercadoLibreIntegration(MCPIntegration):
    name = "mercado_libre"
    label = "Mercado Libre"
    category = "commerce"
    description = "Search Mercado Libre's developer documentation and APIs."
    homepage = "https://mcp.mercadolibre.com/"
    icon = "django_ai_sdk/integrations/mercado_libre/icon.png"
    url = "https://mcp.mercadolibre.com/mcp"
    auth = "token"
    default_tools = []
