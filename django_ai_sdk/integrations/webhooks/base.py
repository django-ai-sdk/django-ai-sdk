from __future__ import annotations

import json
from abc import abstractmethod
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any

import httpx2
from django.http import HttpResponse
from pydantic import BaseModel

from django_ai_sdk.integrations.base import Integration, IntegrationStatus
from django_ai_sdk.logger import get_logger

if TYPE_CHECKING:
    from django.contrib.auth.base_user import AbstractBaseUser
    from django.contrib.auth.models import AnonymousUser
    from django.http import HttpRequest

    from django_ai_sdk.agents.base import Agent

logger = get_logger(__name__)

REPLY_TIMEOUT_SECONDS = 10

UNSIGNED_DEDUP_TTL = 7 * 24 * 60 * 60


class InboundEvent(BaseModel):
    """One platform message; queued as a dict, so keep it to what `reply()` needs."""

    integration: str
    event_id: str
    text: str
    conversation_id: str
    # Where to reply. Empty means the top level.
    thread_ref: str = ""
    external_user_id: str = ""
    workspace_id: str = ""
    reply_token: str = ""
    # A reply in a thread that does not address the agent: answered only in a
    # thread the agent already answered in.
    is_followup: bool = False


def json_body(response: Any) -> dict[str, Any]:
    try:
        body = response.json()
    except ValueError:
        return {}
    return body if isinstance(body, dict) else {}


current_event: ContextVar[InboundEvent | None] = ContextVar("current_event", default=None)


class WebhookIntegration(Integration):
    agent: str = ""

    # Sync, in the request, within the platform's ack window (three seconds for Slack).

    @abstractmethod
    def verify(self, request: HttpRequest) -> bool:
        pass

    @abstractmethod
    def parse(self, request: HttpRequest) -> InboundEvent | HttpResponse | None:
        """Turn a verified request into an event; None ignores, HttpResponse answers directly."""

    def read_json_body(self, request: HttpRequest) -> dict[str, Any] | None:
        try:
            body = json.loads(request.body)
        except ValueError:
            body = None
        if not isinstance(body, dict):
            logger.warning("%s sent a body that is not a JSON object", self.label)
            return None
        return body

    def ack(self, event: InboundEvent) -> HttpResponse:
        """Response sent once the event is queued, before the agent runs."""
        return HttpResponse(status=200)

    dedup_ttl: int = 600

    @abstractmethod
    async def reply(self, event: InboundEvent, text: str) -> None:
        pass

    async def post_reply(
        self,
        url: str,
        *,
        json: dict[str, Any],
        headers: dict[str, str] | None = None,
        client: httpx2.AsyncClient | None = None,
    ) -> httpx2.Response | None:
        try:
            if client is not None:
                return await client.post(url, json=json, headers=headers)
            async with httpx2.AsyncClient(timeout=REPLY_TIMEOUT_SECONDS) as own_client:
                return await own_client.post(url, json=json, headers=headers)
        except httpx2.HTTPError as exc:
            # Class only: the message may hold the URL, with Telegram's bot token.
            logger.error("%s could not be reached to reply: %s", self.label, type(exc).__name__)
            return None

    #: One thread per thread_ref instead of per conversation; no thread_ref, no history.
    thread_per_ref: bool = False

    def thread_scope(self, event: InboundEvent) -> str | None:
        """Key for the stored conversation, or None to keep no history."""
        if not event.conversation_id:
            return None
        scope = f"ai-sdk:webhook:{self.name}:{event.conversation_id}"
        if not self.thread_per_ref:
            return scope
        return f"{scope}:{event.thread_ref}" if event.thread_ref else None

    ANY = "*"

    def allows(self, event: InboundEvent) -> bool:
        return self.allows_sender(event.external_user_id, event.workspace_id)

    def allows_sender(self, external_user_id: str, workspace_id: str = "") -> bool:
        return self.admits("ALLOW_FROM", external_user_id) and self.admits(
            "ALLOW_WORKSPACES", workspace_id
        )

    def has_audience(self) -> bool:
        return bool(self.get_config().get("ALLOW_FROM"))

    def missing_audience(self, senders: str) -> str | None:
        if self.has_audience():
            return None
        return (
            f"No audience. Set AI_SDK_INTEGRATIONS[{self.name!r}]['ALLOW_FROM'] "
            f"to {senders}, or to {self.ANY!r}."
        )

    def admits(self, key: str, value: str) -> bool:
        allowed = self.get_config().get(key) or []
        if not allowed or allowed == self.ANY:
            return True
        if not isinstance(allowed, (list, tuple, set, frozenset)) or not all(
            isinstance(entry, str) for entry in allowed
        ):
            logger.error(
                "AI_SDK_INTEGRATIONS[%r][%r] must be a list of platform ids or %r; "
                "refusing every event until it is one",
                self.name,
                key,
                self.ANY,
            )
            return False
        # Accept ANY inside a list too, since env.list(..., default=["*"]) gives that.
        return self.ANY in allowed or value in allowed

    async def aget_principal(self) -> AbstractBaseUser | None:
        """The RUN_AS user, or None to answer anonymously."""
        from django_ai_sdk.utils import aget_active_user

        identifier = self.secret("RUN_AS")
        user = await aget_active_user(identifier)
        if identifier and user is None:
            logger.error(
                "AI_SDK_INTEGRATIONS[%r]['RUN_AS'] = %r matches no single active user; "
                "answering anonymously",
                self.name,
                identifier,
            )
        return user

    detail_override: str | None = None

    @property
    def detail(self) -> str | None:
        return self.detail_override or self.missing_config() or self.missing_agent()

    @detail.setter
    def detail(self, value: str | None) -> None:
        self.detail_override = value

    def missing_config(self) -> str | None:
        """Why the credentials are incomplete, or None."""
        return None

    def missing_secrets(self, *keys: str, hint: str) -> str | None:
        missing = [key for key in keys if not self.secret(key)]
        if not missing:
            return None
        return (
            f"Missing {', '.join(missing)}. Set them in AI_SDK_INTEGRATIONS[{self.name!r}]: {hint}"
        )

    def missing_agent(self) -> str | None:
        if self.agent_path():
            return None
        return (
            f"No agent configured. Set AI_SDK_INTEGRATIONS[{self.name!r}]['AGENT'] to the "
            f"dotted path of an Agent subclass, such as 'myapp.agents.SupportAgent'."
        )

    def agent_path(self) -> str:
        """The AGENT setting, else the class attribute."""
        return self.secret("AGENT") or self.agent

    def resolve_agent(self) -> Agent | None:
        """The answering agent, or None if the path does not resolve."""
        from django.utils.module_loading import import_string

        from django_ai_sdk.agents.registry import registry

        path = self.agent_path()
        if not path:
            return None
        try:
            agent_class = import_string(path)
        except ImportError:
            logger.exception(
                "AI_SDK_INTEGRATIONS[%r]['AGENT'] = %r cannot be imported", self.name, path
            )
            return None
        agent_id = getattr(agent_class, "_agent_id", "")
        if not agent_id:
            logger.error(
                "%r names %r, which is not a registered Agent subclass; abstract agents "
                "and non-Agent paths cannot answer",
                self.name,
                path,
            )
            return None
        return registry.get(agent_id)

    async def get_tools(
        self,
        user: AbstractBaseUser | AnonymousUser | None = None,
        agent: Agent | None = None,
        thread_id: str = "",
    ) -> list[Any]:
        return []

    async def get_status(
        self,
        user: AbstractBaseUser | AnonymousUser | None = None,
        agent: Agent | None = None,
    ) -> IntegrationStatus:
        return IntegrationStatus.DISCONNECTED if self.detail else IntegrationStatus.ACTIVE

    @property
    def kind(self) -> str:
        return "webhook"
