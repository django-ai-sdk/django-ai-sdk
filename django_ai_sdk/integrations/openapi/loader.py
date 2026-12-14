"""An OpenAPIIntegrationConfig row as an integration: each operation a tool."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any
from urllib.parse import quote

import httpx2

from django_ai_sdk.integrations.base import (
    Integration,
    IntegrationNotConnectable,
    IntegrationStatus,
)
from django_ai_sdk.integrations.openapi.spec import Operation
from django_ai_sdk.logger import get_logger

if TYPE_CHECKING:
    from django.contrib.auth.base_user import AbstractBaseUser
    from django.contrib.auth.models import AnonymousUser
    from haystack.tools import Tool

    from django_ai_sdk.agents.base import Agent
    from django_ai_sdk.integrations.openapi.models import OpenAPIIntegrationConfig

logger = get_logger(__name__)

TIMEOUT = 30


class OpenAPIIntegration(Integration):
    """A REST API by its OpenAPI spec: each operation stored on the row a tool."""

    def __init__(self, row: OpenAPIIntegrationConfig) -> None:
        self.name = row.name
        self.label = row.label or row.name.title()
        self.hint = row.hint
        self.ops = [Operation.from_dict(op) for op in row.tools]
        self.base_url = row.server.rstrip("/")
        self.headers = {str(k): str(v) for k, v in (row.headers or {}).items()}
        self.key_mode = row.key_mode
        self.key_location = row.key_location
        self.key_name = row.key_name
        self.key_prefix = row.key_prefix
        self.shared_key = row.get_shared_key() if row.key_mode == "shared" else ""
        if row.key_mode == "shared" and not self.shared_key:
            self.detail = "Add the shared key."
        # Headers the model may not set: the key and the static ones.
        self._fixed_headers = {self.key_name.lower(), *(h.lower() for h in self.headers)}
        self.supports_connect = row.key_mode == "per_user"
        self.connect_kind = "api_key" if self.supports_connect else None

    async def _key(self, user: AbstractBaseUser | AnonymousUser | None) -> str:
        if self.key_mode == "shared":
            return self.shared_key
        if self.key_mode != "per_user" or user is None or not user.is_authenticated:
            return ""
        from django_ai_sdk.integrations.openapi.models import OpenAPICredential

        credential = await OpenAPICredential.objects.filter(
            user_id=user.pk, integration_name=self.name
        ).afirst()
        return credential.get_key() if credential else ""

    async def get_tools(
        self,
        user: AbstractBaseUser | AnonymousUser | None = None,
        agent: Agent | None = None,
        thread_id: str = "",
    ) -> list[Any]:
        if self.detail:
            return []
        key = await self._key(user)
        if self.key_mode != "none" and not key:
            return []
        return [self._tool(op, key) for op in self.ops]

    async def get_tool_names(
        self, user: AbstractBaseUser | AnonymousUser | None = None
    ) -> list[str]:
        """The operations, without a key or a call: for display."""
        return [] if self.detail else [op.tool_name for op in self.ops]

    async def get_status(
        self,
        user: AbstractBaseUser | AnonymousUser | None = None,
        agent: Agent | None = None,
    ) -> IntegrationStatus:
        if self.detail:
            return IntegrationStatus.DISCONNECTED
        if self.key_mode == "per_user" and not await self._key(user):
            return IntegrationStatus.DISCONNECTED
        return IntegrationStatus.ACTIVE

    async def connect(
        self,
        user: AbstractBaseUser | AnonymousUser | None = None,
        *,
        request: Any = None,
        redirect_uri: str = "",
        credential: str | None = None,
    ) -> dict[str, Any]:
        """Store user's own key. Raises IntegrationNotConnectable without one."""
        if not self.supports_connect:
            raise IntegrationNotConnectable(f"{self.name!r} uses a shared key")
        key = (credential or "").strip()
        if not key:
            raise IntegrationNotConnectable("Paste your key to connect.")
        if user is None or not user.is_authenticated:
            raise IntegrationNotConnectable("Log in to connect.")
        from django_ai_sdk.integrations.openapi.models import OpenAPICredential

        row = await OpenAPICredential.objects.filter(
            user_id=user.pk, integration_name=self.name
        ).afirst() or OpenAPICredential(user_id=user.pk, integration_name=self.name)
        row.set_key(key)
        await row.asave()
        return {"connected": True}

    async def disconnect(self, user: AbstractBaseUser | AnonymousUser | None = None) -> bool:
        if user is None or not user.is_authenticated:
            return False
        from django_ai_sdk.integrations.openapi.models import OpenAPICredential

        deleted, _ = await OpenAPICredential.objects.filter(
            user_id=user.pk, integration_name=self.name
        ).adelete()
        return deleted > 0

    def _tool(self, op: Operation, key: str) -> Tool:
        from haystack.tools import Tool

        async def call(**arguments: Any) -> str:
            return await self.call(op, key, arguments)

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

    async def call(self, op: Operation, key: str, arguments: dict[str, Any]) -> str:
        """One request for op; the answer, or an error the model can read."""
        path = op.path
        query: dict[str, Any] = {}
        headers = {"Accept": "application/json", **self.headers}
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
            elif param.location == "header" and param.name.lower() not in self._fixed_headers:
                headers[param.name] = str(value)
        if "{" in path:
            return _error(f"Missing a path parameter for {op.path}.")
        if key and self.key_location == "header":
            headers[self.key_name] = f"{self.key_prefix}{key}"
        elif key and self.key_location == "query":
            query[self.key_name] = key

        try:
            async with httpx2.AsyncClient(timeout=TIMEOUT, follow_redirects=False) as client:
                response = await client.request(
                    op.method.upper(),
                    f"{self.base_url}{path}",
                    params=query or None,
                    json=arguments.get("body") if op.body_schema is not None else None,
                    headers=headers,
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
