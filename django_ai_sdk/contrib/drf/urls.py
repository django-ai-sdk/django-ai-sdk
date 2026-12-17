from __future__ import annotations

from django.apps import apps
from django.urls import path
from rest_framework.routers import DefaultRouter

from django_ai_sdk.contrib.drf.views import (
    AgentViewSet,
    IntegrationViewSet,
    MCPServerViewSet,
    MemoryViewSet,
    MessageViewSet,
    OpenAPIIntegrationViewSet,
    RuntimeAgentViewSet,
    ThreadViewSet,
    WorkflowViewSet,
)
from django_ai_sdk.views.chat import ChatView, ResumeChat, StopChat

router = DefaultRouter()
router.register("threads", ThreadViewSet, basename="ai-sdk-thread")
router.register("messages", MessageViewSet, basename="ai-sdk-message")
router.register("agents", AgentViewSet, basename="ai-sdk-agent")
router.register("runtime-agents", RuntimeAgentViewSet, basename="ai-sdk-runtime-agent")
router.register("memories", MemoryViewSet, basename="ai-sdk-memory")
if apps.is_installed("django_ai_sdk.workflows"):
    router.register("workflows", WorkflowViewSet, basename="ai-sdk-workflow")
if apps.is_installed("django_ai_sdk.integrations.mcp"):
    router.register("integrations/mcp-servers", MCPServerViewSet, basename="ai-sdk-mcp-server")
if apps.is_installed("django_ai_sdk.integrations.openapi"):
    router.register("integrations/apis", OpenAPIIntegrationViewSet, basename="ai-sdk-openapi")
router.register("integrations", IntegrationViewSet, basename="ai-sdk-integration")

urlpatterns = [
    path("threads/<str:thread_id>/chat/", ChatView.as_view(), name="ai-sdk-chat"),
    path("threads/<str:thread_id>/stream/", ResumeChat.as_view(), name="ai-sdk-chat-resume"),
    path("threads/<str:thread_id>/stop/", StopChat.as_view(), name="ai-sdk-chat-stop"),
    *router.urls,
]
