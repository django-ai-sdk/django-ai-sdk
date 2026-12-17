"""An OpenAPIIntegrationConfig row as an integration: each operation a tool."""

from __future__ import annotations

import asyncio
import base64
import json
from functools import partial
from typing import TYPE_CHECKING, Any
from urllib.parse import quote

import httpx2

from django_ai_sdk.errors import UserError
from django_ai_sdk.integrations.base import Integration, IntegrationStatus
from django_ai_sdk.integrations.security import resolve_public_address
from django_ai_sdk.logger import get_logger

if TYPE_CHECKING:
    from django.contrib.auth.base_user import AbstractBaseUser
    from django.contrib.auth.models import AnonymousUser
    from haystack.tools import Tool

    from django_ai_sdk.agents.base import Agent
    from django_ai_sdk.integrations.openapi.models import OpenAPIIntegrationConfig
    from django_ai_sdk.integrations.openapi.spec import KeyPlacement, Operation

logger = get_logger(__name__)


class OpenAPIIntegration(Integration):
    """A REST API by its OpenAPI spec: each operation of the row a tool."""

    placement: KeyPlacement

    def __init__(self, row: OpenAPIIntegrationConfig) -> None:
        self.name = row.name
        self.label = row.label or row.name.title()
        self.hint = row.hint
        self.owner_id = row.owner_id
        self.key = row.get_key()
        try:
            server, self.operations, self.placement = row.resolve()
            if self.key and self.placement.is_basic_auth:
                self.key = base64.b64encode(self.key.encode()).decode()
        except UserError as exc:
            server, self.operations, self.detail = "", [], str(exc)
        self.base_url = server.rstrip("/")

    async def get_tools(
        self,
        user: AbstractBaseUser | AnonymousUser | None = None,
        agent: Agent | None = None,
        thread_id: str = "",
    ) -> list[Any]:
        return [self.build_tool(op) for op in self.operations]

    async def get_status(
        self,
        user: AbstractBaseUser | AnonymousUser | None = None,
        agent: Agent | None = None,
    ) -> IntegrationStatus:
        return IntegrationStatus.DISCONNECTED if self.detail else IntegrationStatus.ACTIVE

    def build_tool(self, op: Operation) -> Tool:
        from haystack.tools import Tool

        return Tool(
            name=op.tool_name,
            description=op.description,
            parameters=op.input_schema(),
            async_function=partial(self.call, op),
        )

    async def call(self, op: Operation, /, **arguments: Any) -> str:
        """One request for op; the answer, or an error the model can read."""
        path = op.path
        query: dict[str, Any] = {}
        headers = {"Accept": "application/json"}
        for param in op.parameters:
            if param.name in arguments:
                value = arguments[param.name]
            elif "default" in (param.schema or {}):
                value = param.schema["default"]
            else:
                continue
            if param.location == "path":
                if str(value).strip(".") == "":
                    return _error(f"{param.name} can't be {value!r}.")
                path = path.replace(f"{{{param.name}}}", quote(str(value), safe=""))
            elif param.location == "query":
                query[param.name] = value
            elif param.location == "header" and param.name.lower() != self.placement.name.lower():
                headers[param.name] = str(value)
        if "{" in path:
            return _error(f"Missing a path parameter for {op.path}.")
        if self.key:
            target = query if self.placement.location == "query" else headers
            target[self.placement.name] = f"{self.placement.prefix}{self.key}"

        url = httpx2.URL(f"{self.base_url}{path}")
        try:
            address = await asyncio.to_thread(resolve_public_address, str(url))
        except UserError as exc:
            logger.warning("[%s] %s refused: %s", self.name, op.tool_name, exc)
            return _error(f"{self.label} could not be reached.")
        headers["Host"] = url.netloc.decode("ascii")
        try:
            async with httpx2.AsyncClient(timeout=30, follow_redirects=False) as client:
                response = await client.request(
                    op.method.upper(),
                    url.copy_with(host=address),
                    params=query or None,
                    json=arguments.get("body") if op.body_schema is not None else None,
                    headers=headers,
                    extensions={"sni_hostname": url.host},
                )
        except httpx2.HTTPError as exc:
            logger.warning("[%s] %s failed: %s", self.name, op.tool_name, exc)
            return _error(f"{self.label} could not be reached.")

        text = response.text
        if response.status_code >= 400:
            return _error(
                f"{self.label} refused the request ({response.status_code}).",
                detail=text[:2000],
            )
        return text or json.dumps({"status": "ok"})


def _error(message: str, detail: str = "") -> str:
    return json.dumps({"error": message, "detail": detail} if detail else {"error": message})
