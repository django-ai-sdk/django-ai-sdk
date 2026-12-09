from __future__ import annotations

from typing import TYPE_CHECKING

from django.http import HttpRequest, HttpResponse, JsonResponse
from django.views import View

from django_ai_sdk.agents.services import AgentService
from django_ai_sdk.errors import NotFound, error_response
from django_ai_sdk.views.schemas import ChatRequest

if TYPE_CHECKING:
    from django_ai_sdk import Agent
    from django_ai_sdk.types import UserType


class ChatView(View):
    """Without a thread nothing is stored; CHAT is checked either way."""

    http_method_names = ["post"]
    agent: str | None = None

    async def post(self, request: HttpRequest, thread_id: str | None = None) -> HttpResponse:
        user = await request.auser()
        try:
            payload = ChatRequest.model_validate_json(request.body)
            agent = await self.get_agent(thread_id, user)
            return await agent.as_view(payload.messages, thread_id=thread_id, user=user)
        except Exception as exc:
            return self.error_response(exc)

    async def get_agent(self, thread_id: str | None, user: UserType) -> Agent:
        if thread_id is not None:
            return await AgentService.get_agent(thread_id, user=user)
        if self.agent is None:
            raise NotFound("ChatView without a thread needs an agent")
        return await AgentService.get(self.agent)

    def error_response(self, exc: Exception) -> HttpResponse:
        """A coded error body (see :mod:`django_ai_sdk.errors`); never the exception text."""
        status, body = error_response(exc)
        return JsonResponse(body, status=status)


def get_resume_offset(request: HttpRequest) -> int:
    try:
        if "offset" in request.GET:
            return max(int(request.GET["offset"]), 0)
        if last := request.headers.get("Last-Event-ID"):
            return int(last) + 1
    except ValueError:
        pass
    return 0


class ResumeChat(View):
    http_method_names = ["get"]

    async def get(self, request: HttpRequest, thread_id: str) -> HttpResponse:
        user = await request.auser()
        try:
            agent = await AgentService.get_agent(thread_id, user=user)
            return await agent.resume_view(thread_id, get_resume_offset(request), user=user)
        except Exception as exc:
            status, body = error_response(exc)
            return JsonResponse(body, status=status)


class StopChat(View):
    http_method_names = ["post"]

    async def post(self, request: HttpRequest, thread_id: str) -> HttpResponse:
        user = await request.auser()
        try:
            agent = await AgentService.get_agent(thread_id, user=user)
            await agent.stop_turn(thread_id, user=user)
        except Exception as exc:
            status, body = error_response(exc)
            return JsonResponse(body, status=status)
        return HttpResponse(status=204)
