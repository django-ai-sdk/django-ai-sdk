"""An OpenAPIIntegrationConfig row as an integration: each operation a tool."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
from functools import partial
from typing import TYPE_CHECKING, Any
from urllib.parse import quote
from weakref import WeakKeyDictionary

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

MAX_RESPONSE_CHARS = 100_000
TRUNCATED = f"\n[truncated after {MAX_RESPONSE_CHARS:,} characters]"


class OpenAPIIntegration(Integration):
    """A REST API by its OpenAPI spec: each operation of the row a tool."""

    placement: KeyPlacement

    def __init__(self, row: OpenAPIIntegrationConfig) -> None:
        self.name = row.name
        self.label = row.label or row.name.title()
        self.hint = row.hint
        self.owner_id = row.owner_id
        self.clients: WeakKeyDictionary[asyncio.AbstractEventLoop, httpx2.AsyncClient] = (
            WeakKeyDictionary()
        )
        self.key = row.get_key()
        try:
            if row.key and not self.key:
                raise UserError(
                    f"The stored key of {self.name!r} can't be decrypted; set it again."
                )
            self.operations = row.get_operations()
            server = row.get_base_url()
            self.placement = row.get_key_placement()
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
        return [self.build_tool(operation) for operation in self.operations]

    async def get_status(
        self,
        user: AbstractBaseUser | AnonymousUser | None = None,
        agent: Agent | None = None,
    ) -> IntegrationStatus:
        return IntegrationStatus.DISCONNECTED if self.detail else IntegrationStatus.ACTIVE

    async def reconnect(self, user: AbstractBaseUser | AnonymousUser | None = None) -> None:
        client = self.clients.pop(asyncio.get_running_loop(), None)
        self.clients.clear()
        if client is not None:
            await client.aclose()

    def get_client(self) -> httpx2.AsyncClient:
        """This event loop's client, opened on first use and kept for the next calls."""
        loop = asyncio.get_running_loop()
        client = self.clients.get(loop)
        if client is None or client.is_closed:
            client = httpx2.AsyncClient(timeout=30, follow_redirects=False)
            self.clients[loop] = client
        return client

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
            elif "default" in param.schema:
                value = param.schema["default"]
            else:
                continue
            if param.location == "path":
                if str(value).strip(".") == "":
                    return get_error_answer(f"{param.name} can't be {value!r}.")
                path = path.replace(f"{{{param.name}}}", quote(str(value), safe=""))
            elif param.location == "query":
                query[param.name] = value
            elif param.location == "header" and param.name.lower() != self.placement.name.lower():
                headers[param.name] = str(value)
        if "{" in path:
            return get_error_answer(f"Missing a path parameter for {op.path}.")
        if self.key:
            target = query if self.placement.location == "query" else headers
            target[self.placement.name] = f"{self.placement.prefix}{self.key}"

        url = httpx2.URL(f"{self.base_url}{path}")
        try:
            address = await asyncio.to_thread(resolve_public_address, str(url))
        except UserError as exc:
            logger.warning("[%s] %s refused: %s", self.name, op.tool_name, exc)
            return get_error_answer(f"{self.label} could not be reached.")
        headers["Host"] = url.netloc.decode("ascii")
        try:
            async with self.get_client().stream(
                op.method.upper(),
                url.copy_with(host=address),
                params=query or None,
                json=arguments.get("body") if op.body_schema is not None else None,
                headers=headers,
                extensions={"sni_hostname": url.host},
            ) as response:
                text = await get_capped_text(response)
        except httpx2.HTTPError as exc:
            logger.warning("[%s] %s failed: %s", self.name, op.tool_name, exc)
            return get_error_answer(f"{self.label} could not be reached.")

        if response.status_code >= 400:
            level = logging.WARNING if response.status_code >= 500 else logging.INFO
            logger.log(level, "[%s] %s answered %s", self.name, op.tool_name, response.status_code)
            return get_error_answer(
                f"{self.label} refused the request ({response.status_code}).",
                detail=text[:2000],
            )
        return text or json.dumps({"status": "ok"})


async def get_capped_text(response: httpx2.Response) -> str:
    """The body as text, cut after MAX_RESPONSE_CHARS with a marker."""
    parts: list[str] = []
    size = 0
    async for chunk in response.aiter_text():
        parts.append(chunk)
        size += len(chunk)
        if size > MAX_RESPONSE_CHARS:
            return "".join(parts)[:MAX_RESPONSE_CHARS] + TRUNCATED
    return "".join(parts)


def get_error_answer(message: str, detail: str = "") -> str:
    return json.dumps({"error": message, "detail": detail} if detail else {"error": message})
