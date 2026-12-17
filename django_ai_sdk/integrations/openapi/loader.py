"""An OpenAPIIntegrationConfig row as an integration: each operation a tool."""

from __future__ import annotations

import asyncio
import base64
import json
from typing import TYPE_CHECKING, Any
from urllib.parse import quote

import httpx2

from django_ai_sdk.errors import UserError
from django_ai_sdk.integrations.base import Integration, IntegrationStatus
from django_ai_sdk.integrations.openapi.spec import BEARER
from django_ai_sdk.integrations.security import resolve_public_address
from django_ai_sdk.logger import get_logger

if TYPE_CHECKING:
    from django.contrib.auth.base_user import AbstractBaseUser
    from django.contrib.auth.models import AnonymousUser
    from haystack.tools import Tool

    from django_ai_sdk.agents.base import Agent
    from django_ai_sdk.integrations.openapi.models import OpenAPIIntegrationConfig
    from django_ai_sdk.integrations.openapi.spec import Operation

logger = get_logger(__name__)

TIMEOUT = 30


class OpenAPIIntegration(Integration):
    """A REST API by its OpenAPI spec: each operation of the row a tool."""

    def __init__(self, row: OpenAPIIntegrationConfig) -> None:
        self.name = row.name
        self.label = row.label or row.name.title()
        self.hint = row.hint
        self.key = row.get_key()
        # A row saved around save() (update(), a fixture) may hold a bad spec.
        try:
            server, self.ops = row.resolve()
            self.placement = row.key_placement()
        except UserError as exc:
            server, self.ops, self.detail = "", [], str(exc)
            self.placement = BEARER
        self.base_url = server.rstrip("/")

    async def get_tools(
        self,
        user: AbstractBaseUser | AnonymousUser | None = None,
        agent: Agent | None = None,
        thread_id: str = "",
    ) -> list[Any]:
        if self.detail:
            return []
        return [self._tool(op) for op in self.ops]

    async def get_tool_names(
        self, user: AbstractBaseUser | AnonymousUser | None = None
    ) -> list[str]:
        """The operations, without a call: for display."""
        return [] if self.detail else [op.tool_name for op in self.ops]

    async def get_status(
        self,
        user: AbstractBaseUser | AnonymousUser | None = None,
        agent: Agent | None = None,
    ) -> IntegrationStatus:
        return IntegrationStatus.DISCONNECTED if self.detail else IntegrationStatus.ACTIVE

    def _tool(self, op: Operation) -> Tool:
        from haystack.tools import Tool

        async def call(**arguments: Any) -> str:
            return await self.call(op, arguments)

        def call_sync(**arguments: Any) -> str:
            from asgiref.sync import async_to_sync

            return async_to_sync(call)(**arguments)

        return Tool(
            name=op.tool_name,
            description=op.description,
            parameters=op.input_schema(),
            function=call_sync,
            async_function=call,
        )

    async def call(self, op: Operation, arguments: dict[str, Any]) -> str:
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
                # quote() keeps dots, so ".." could walk to another path on the host.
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
            placement = self.placement
            key = base64.b64encode(self.key.encode()).decode() if placement.basic else self.key
            if placement.location == "query":
                query[placement.name] = key
            else:
                headers[placement.name] = f"{placement.prefix}{key}"

        url = httpx2.URL(f"{self.base_url}{path}")
        try:
            address = await asyncio.to_thread(resolve_public_address, str(url))
        except UserError as exc:
            logger.warning("[%s] %s refused: %s", self.name, op.tool_name, exc)
            return _error(f"{self.label} could not be reached.")
        headers["Host"] = url.netloc.decode("ascii")
        try:
            async with httpx2.AsyncClient(timeout=TIMEOUT, follow_redirects=False) as client:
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
