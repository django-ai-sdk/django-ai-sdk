from __future__ import annotations

from django_ai_sdk.integrations.mcp.loader import MCPIntegration


class GoogleBigQueryIntegration(MCPIntegration):
    name = "google_bigquery"
    label = "Google BigQuery"
    category = "data"
    description = "List datasets and run SQL queries in Google BigQuery."
    homepage = "https://docs.cloud.google.com/bigquery/docs/reference/mcp"
    icon = "django_ai_sdk/integrations/google_bigquery/icon.png"
    url = "https://bigquery.googleapis.com/mcp"
    auth = "token"
    default_tools = []
