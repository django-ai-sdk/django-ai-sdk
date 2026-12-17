from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING, Any, cast

from asgiref.sync import async_to_sync
from rest_framework.decorators import action
from rest_framework.response import Response

from django_ai_sdk import Agent
from django_ai_sdk.agents import services as agent_services
from django_ai_sdk.agents.config import get_runtime_agent_bases, get_tool_registry
from django_ai_sdk.agents.services import AgentCreateData, AgentService, AgentUpdateData
from django_ai_sdk.contrib.drf import serializers as s
from django_ai_sdk.contrib.drf.base import ApiViewSet
from django_ai_sdk.errors import NotFound
from django_ai_sdk.integrations import services as integration_services
from django_ai_sdk.integrations.mcp import servers as mcp_server_services
from django_ai_sdk.integrations.mcp.schemas import MCPServerOut
from django_ai_sdk.integrations.openapi import services as openapi_services
from django_ai_sdk.integrations.openapi.schemas import OpenAPIIntegrationOut
from django_ai_sdk.logger import get_logger
from django_ai_sdk.memories import services as memory_services
from django_ai_sdk.permissions import Operation, PermissionDenied
from django_ai_sdk.storage import services as thread_services
from django_ai_sdk.tracing import services as trace_services
from django_ai_sdk.views import permissions as object_permissions
from django_ai_sdk.views.files import (
    artifact_file_response,
    source_file_response,
    source_page_response,
    thread_file_response,
)
from django_ai_sdk.views.schemas import Message
from django_ai_sdk.workflows import services as workflow_services

if TYPE_CHECKING:
    from django.http import FileResponse, HttpResponse
    from rest_framework.request import Request

    from django_ai_sdk.integrations.mcp.models import MCPServerConfig
    from django_ai_sdk.integrations.openapi.models import OpenAPIIntegrationConfig

logger = get_logger(__name__)

NO_CONTENT = 204
ID = r"[^/]+"

get_agent = async_to_sync(AgentService.get)
get_thread_agent = async_to_sync(AgentService.get_agent)
check_agent_perms = async_to_sync(AgentService.has_perms)


def chat_messages(agent: Agent, validated: dict[str, Any]) -> list[Any]:
    return agent.protocol_handler.to_chat_messages(
        [Message.model_validate(m) for m in validated["messages"]]
    )


class ThreadViewSet(ApiViewSet):
    """Threads, their messages, traces, linked memories and uploaded files.

    Chat (streaming) is ``ChatView`` at ``threads/<id>/chat/``, see ``urls.py``.
    """

    lookup_field = "thread_id"
    lookup_value_regex = ID
    serializer_classes = {
        "create": s.ChatRequestSerializer,
        "partial_update": s.ThreadUpdateSerializer,
        "run": s.ChatRequestSerializer,
        "rate_message": s.RateMessageSerializer,
        "connect_memories": s.BulkConnectSerializer,
        "toggle_memory": s.ToggleActiveSerializer,
    }

    def list(self, request: Request) -> Response:
        limit, offset = self.page(request)
        threads = thread_services.list_threads(user=request.user, limit=limit, offset=offset)
        return Response(s.ThreadListSerializer(threads, many=True).data)

    def create(self, request: Request) -> Response:
        serializer = self.get_serializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        agent_id = serializer.validated_data.get("agent_id") or ""
        thread_id = thread_services.create_thread(agent_id=agent_id, user=request.user)
        memory_services.link_memories(agent_id, thread_id, user=request.user)
        return Response({"thread_id": thread_id}, status=201)

    def retrieve(self, request: Request, thread_id: str) -> Response:
        data = thread_services.get_thread_history(thread_id, user=request.user)
        thread_services.keep_own_feedback(data, request.user)
        data["permissions"] = object_permissions.thread_permissions(request.user, thread_id)
        return Response(s.ThreadDetailSerializer(data).data)

    def partial_update(self, request: Request, thread_id: str) -> Response:
        """Rename the thread and/or switch it to another agent, moving the memories along."""
        serializer = self.get_serializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        agent_id = serializer.validated_data.get("agent_id")
        title = serializer.validated_data.get("title")
        if agent_id:
            get_agent(agent_id)
        thread = thread_services.get_thread(thread_id, user=request.user)
        if thread is None:
            raise NotFound("Thread not found")
        if agent_id:
            if thread.agent_id:
                memory_services.unlink_memories(thread.agent_id, thread_id, user=request.user)
            thread_services.update_thread(
                thread_id, metadata={"agent_id": agent_id}, user=request.user
            )
            memory_services.link_memories(agent_id, thread_id, user=request.user)
        if title:
            thread_services.update_thread(thread_id, title=title, user=request.user)
        thread = thread_services.get_thread(thread_id, user=request.user)
        return Response(s.ThreadSerializer(thread).data)

    def destroy(self, request: Request, thread_id: str) -> Response:
        if not thread_services.delete_thread(thread_id, user=request.user):
            raise NotFound("Thread not found")
        return Response(status=NO_CONTENT)

    @action(detail=False, methods=["delete"], url_path="all")
    def delete_all(self, request: Request) -> Response:
        deleted = thread_services.delete_all_threads(user=request.user)
        return Response({"deleted_count": deleted})

    @action(detail=True, methods=["post"])
    def run(self, request: Request, thread_id: str) -> Response:
        """Run the thread's agent to completion and return the whole reply."""
        serializer = self.get_serializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        agent = get_thread_agent(thread_id, user=request.user)
        check_agent_perms(request.user, Operation.CHAT, agent=agent)
        messages = chat_messages(agent, serializer.validated_data)
        result, blocked = async_to_sync(AgentService.arun_reply)(
            agent, messages, user=request.user, thread_id=thread_id
        )
        return Response({"result": result, "thread_id": thread_id, "blocked": blocked})

    @action(
        detail=True,
        methods=["get"],
        url_path=rf"artifacts/(?P<artifact_id>{ID})/files/(?P<file_id>{ID})",
    )
    def artifact_file(
        self, request: Request, thread_id: str, artifact_id: str, file_id: str
    ) -> FileResponse:
        return artifact_file_response(thread_id, artifact_id, file_id, user=request.user)

    @action(detail=True, methods=["get"])
    def sources(self, request: Request, thread_id: str) -> Response:
        """Every source found in the thread"""
        return Response(
            {"sources": thread_services.get_thread_sources(thread_id, user=request.user)}
        )

    @action(detail=True, methods=["get"], url_path="file-meta")
    def file_meta(self, request: Request, thread_id: str) -> Response:
        meta = thread_services.get_thread_file_meta(thread_id, user=request.user)
        return Response(s.ThreadFileMetaSerializer(meta).data)

    @action(detail=True, methods=["get"])
    def traces(self, request: Request, thread_id: str) -> Response:
        query = s.TraceQuerySerializer(data=request.query_params)
        query.is_valid(raise_exception=True)
        limit, offset = self.page(request)
        traces = trace_services.thread_traces(
            thread_id,
            user=request.user,
            limit=limit,
            offset=offset,
            **query.validated_data,
        )
        return Response(s.TraceSerializer(traces, many=True).data)

    @action(detail=True, methods=["get"])
    def tokens(self, request: Request, thread_id: str) -> Response:
        usage = trace_services.thread_token_usage(thread_id, user=request.user)
        return Response(s.TokenUsageSerializer(usage).data)

    @action(detail=True, methods=["post"], url_path=rf"messages/(?P<message_id>{ID})/rate")
    def rate_message(self, request: Request, thread_id: str, message_id: str) -> Response:
        serializer = self.get_serializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        thread_services.rate_message(
            thread_id,
            message_id,
            serializer.validated_data.get("rating"),
            feedback=serializer.validated_data["feedback"],
            user=request.user,
        )
        return Response({"id": message_id, "is_deleted": False})

    @action(detail=True, methods=["post"], url_path=rf"messages/(?P<message_id>{ID})/delete")
    def delete_message(self, request: Request, thread_id: str, message_id: str) -> Response:
        thread_services.delete_message(thread_id, message_id, user=request.user)
        return Response({"id": message_id, "is_deleted": True})

    @action(
        detail=True,
        methods=["post"],
        url_path=rf"messages/(?P<message_id>{ID})/restore",
    )
    def restore_message(self, request: Request, thread_id: str, message_id: str) -> Response:
        thread_services.restore_message(thread_id, message_id, user=request.user)
        return Response({"id": message_id, "is_deleted": False})

    @action(detail=True, methods=["get"])
    def memories(self, request: Request, thread_id: str) -> Response:
        limit, offset = self.page(request)
        memories = memory_services.list_thread_memories(
            thread_id, user=request.user, limit=limit, offset=offset
        )
        return Response(s.ThreadMemorySerializer(memories, many=True).data)

    @memories.mapping.post
    def connect_memories(self, request: Request, thread_id: str) -> Response:
        serializer = self.get_serializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        memories = memory_services.bulk_connect_memories(
            thread_id, serializer.validated_data["memory_ids"], user=request.user
        )
        return Response(s.ThreadMemorySerializer(memories, many=True).data)

    @action(detail=True, methods=["patch"], url_path=rf"memories/(?P<memory_id>{ID})")
    def toggle_memory(self, request: Request, thread_id: str, memory_id: str) -> Response:
        serializer = self.get_serializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        memory = memory_services.toggle_memory_active(
            thread_id, memory_id, serializer.validated_data["active"], user=request.user
        )
        return Response(s.ThreadMemorySerializer(memory).data)

    @toggle_memory.mapping.delete
    def disconnect_memory(self, request: Request, thread_id: str, memory_id: str) -> Response:
        memory_services.disconnect_memory_from_thread(thread_id, memory_id, user=request.user)
        return Response(status=NO_CONTENT)

    @action(detail=True, methods=["get"])
    def files(self, request: Request, thread_id: str) -> Response:
        limit, offset = self.page(request)
        files = memory_services.list_thread_files(
            thread_id, user=request.user, limit=limit, offset=offset
        )
        return Response(s.DocumentSerializer(files, many=True).data)

    @files.mapping.post
    def upload_file(self, request: Request, thread_id: str) -> Response:
        uploaded = memory_services.upload_thread_file(
            thread_id, request.FILES["file"], user=request.user
        )
        return Response(s.UploadResultSerializer(uploaded).data, status=202)

    @action(detail=True, methods=["delete"], url_path=rf"files/(?P<doc_id>{ID})")
    def delete_file(self, request: Request, thread_id: str, doc_id: str) -> Response:
        memory_services.delete_thread_file(thread_id, doc_id, user=request.user)
        return Response(status=NO_CONTENT)

    @action(detail=True, methods=["get"], url_path=rf"files/(?P<doc_id>{ID})/download")
    def download_file(self, request: Request, thread_id: str, doc_id: str) -> FileResponse:
        """The file's bytes. Only raster images render inline; everything else downloads."""
        return thread_file_response(thread_id, doc_id, user=request.user)

    @action(detail=True, methods=["get"], url_path=rf"files/(?P<doc_id>{ID})/status")
    def file_status(self, request: Request, thread_id: str, doc_id: str) -> Response:
        status = memory_services.get_document_status(doc_id, user=request.user)
        return Response(s.DocumentStatusSerializer(status).data)


class MessageViewSet(ApiViewSet):
    """Traces and token usage for one assistant message."""

    lookup_field = "message_id"
    lookup_value_regex = ID

    @action(detail=True, methods=["get"])
    def traces(self, request: Request, message_id: str) -> Response:
        query = s.TraceQuerySerializer(data=request.query_params)
        query.is_valid(raise_exception=True)
        limit, offset = self.page(request)
        traces = trace_services.message_traces(
            message_id,
            user=request.user,
            operation_name=query.validated_data["operation_name"],
            limit=limit,
            offset=offset,
        )
        return Response(s.TraceSerializer(traces, many=True).data)

    @action(detail=True, methods=["get"])
    def tokens(self, request: Request, message_id: str) -> Response:
        usage = trace_services.message_token_usage(message_id, user=request.user)
        return Response(s.TokenUsageSerializer(usage).data)


class AgentViewSet(ApiViewSet):
    """Every agent the caller may use, code-declared or runtime."""

    lookup_field = "agent_id"
    lookup_value_regex = ID
    serializer_classes = {"run": s.ChatRequestSerializer}

    def list(self, request: Request) -> Response:
        limit, offset = self.page(request)
        agents = agent_services.list_agents(user=request.user, limit=limit, offset=offset)
        return Response(s.AgentSummarySerializer(agents, many=True).data)

    def retrieve(self, request: Request, agent_id: str) -> Response:
        agent = get_agent(agent_id)
        info = agent_services.get_agent_info(agent_id, user=request.user)
        permissions = object_permissions.agent_permissions(request.user, agent_id)
        data = {
            **info.model_dump(),
            "instructions": agent.get_system_prompt() if permissions.can_manage else "",
            "permissions": permissions,
        }
        return Response(s.AgentInfoSerializer(data).data)

    @action(detail=True, methods=["get"])
    def tools(self, request: Request, agent_id: str) -> Response:
        agent = get_agent(agent_id)
        self._check(request, agent, Operation.VIEW_AGENT)
        integrations: list[Any] = []
        try:
            integrations = agent_services.get_integration_status(agent, user=request.user)
        except Exception:
            logger.exception("Failed to load integration status for agent %s", agent_id)
        integration_tools = {name for s in integrations for name in s.tool_names}
        tools: list[dict[str, str]] = []
        try:
            tools = [
                {
                    "label": getattr(t, "label", None) or t.name.replace("_", " ").title(),
                    "description": t.description or "",
                }
                for t in async_to_sync(agent.get_tools)()
                if getattr(t, "name", None) not in integration_tools
            ]
        except Exception:
            logger.exception("Failed to build tools for agent %s", agent_id)
        return Response(s.AgentToolsSerializer({"tools": tools, "integrations": integrations}).data)

    @action(detail=True, methods=["post"])
    def run(self, request: Request, agent_id: str) -> Response:
        """Stateless run: no thread, the whole reply at once."""
        serializer = self.get_serializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        agent = get_agent(agent_id)
        check_agent_perms(request.user, Operation.CHAT, agent=agent)
        messages = chat_messages(agent, serializer.validated_data)
        result, blocked = async_to_sync(AgentService.arun_reply)(agent, messages, user=request.user)
        return Response({"result": result, "thread_id": "", "blocked": blocked})

    @action(detail=True, methods=["post"])
    def reindex(self, request: Request, agent_id: str) -> Response:
        query = s.ReindexQuerySerializer(data=request.query_params)
        query.is_valid(raise_exception=True)
        agent = get_agent(agent_id)
        self._check(request, agent, Operation.UPDATE_AGENT)
        result = async_to_sync(Agent.reindex)(
            agent,
            query.validated_data["memory_id"],
            query.validated_data["force_rebuild"],
        )
        return Response({"success": bool(result)})

    def _check(self, request: Request, agent: Any, operation: Operation) -> None:
        check_agent_perms(
            request.user,
            operation,
            obj=agent.config if agent.is_runtime else None,
            agent=agent,
        )


class RuntimeAgentViewSet(ApiViewSet):
    """Agents configured in the database, and who they are shared with."""

    lookup_field = "runtime_id"
    lookup_value_regex = ID
    serializer_classes = {
        "create": s.RuntimeAgentCreateSerializer,
        "partial_update": s.RuntimeAgentUpdateSerializer,
        "add_user": s.AddUserSerializer,
        "update_user": s.UpdateUserSerializer,
        "add_group": s.AddGroupSerializer,
    }

    def list(self, request: Request) -> Response:
        configs = agent_services.list_runtime_agents(user=request.user)
        return Response([self._with_permissions(request, config) for config in configs])

    def create(self, request: Request) -> Response:
        serializer = self.get_serializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        data = dict(serializer.validated_data)
        users, groups = data.pop("users"), data.pop("groups")
        config = agent_services.create_runtime_agent(
            cast("AgentCreateData", data), user=request.user
        )
        for entry in users:
            with contextlib.suppress(PermissionDenied, ValueError):
                agent_services.add_agent_user(
                    str(config.id),
                    entry["user_id"],
                    entry["can_manage"],
                    user=request.user,
                )
        for group in groups:
            with contextlib.suppress(PermissionDenied, ValueError):
                agent_services.add_agent_group(
                    str(config.id),
                    group["group_id"],
                    group["can_manage"],
                    user=request.user,
                )
        return Response(self._with_permissions(request, config), status=201)

    def retrieve(self, request: Request, runtime_id: str) -> Response:
        config = agent_services.get_runtime_agent(runtime_id, user=request.user)
        return Response(self._with_permissions(request, config))

    def partial_update(self, request: Request, runtime_id: str) -> Response:
        serializer = self.get_serializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        data = cast("AgentUpdateData", dict(serializer.validated_data))
        config = agent_services.update_runtime_agent(runtime_id, data, user=request.user)
        return Response(self._with_permissions(request, config))

    def destroy(self, request: Request, runtime_id: str) -> Response:
        agent_services.delete_runtime_agent(runtime_id, user=request.user)
        return Response(status=NO_CONTENT)

    @action(detail=False, methods=["get"])
    def bases(self, request: Request) -> Response:
        return Response(
            [
                {
                    "path": f"{cls.__module__}.{cls.__qualname__}",
                    "name": cls.__name__,
                    "base_system_prompt": getattr(cls, "base_system_prompt", None),
                }
                for cls in get_runtime_agent_bases()
            ]
        )

    @action(detail=False, methods=["get"], url_path="tools")
    def available_tools(self, request: Request) -> Response:
        return Response([{"key": k, "path": p} for k, p in get_tool_registry().items()])

    @action(detail=True, methods=["get"])
    def users(self, request: Request, runtime_id: str) -> Response:
        users = agent_services.list_agent_users(runtime_id, user=request.user)
        return Response(s.AgentMemberSerializer(users, many=True).data)

    @users.mapping.post
    def add_user(self, request: Request, runtime_id: str) -> Response:
        serializer = self.get_serializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        entry = agent_services.add_agent_user(
            runtime_id,
            serializer.validated_data["user_id"],
            serializer.validated_data["can_manage"],
            user=request.user,
        )
        return Response(s.AgentMemberSerializer(entry).data, status=201)

    @action(detail=True, methods=["patch"], url_path=rf"users/(?P<user_id>{ID})")
    def update_user(self, request: Request, runtime_id: str, user_id: str) -> Response:
        serializer = self.get_serializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        entry = agent_services.update_agent_user(
            runtime_id,
            user_id,
            serializer.validated_data["can_manage"],
            user=request.user,
        )
        return Response(s.AgentMemberSerializer(entry).data)

    @update_user.mapping.delete
    def remove_user(self, request: Request, runtime_id: str, user_id: str) -> Response:
        agent_services.remove_agent_user(runtime_id, user_id, user=request.user)
        return Response(status=NO_CONTENT)

    @action(detail=True, methods=["get"])
    def groups(self, request: Request, runtime_id: str) -> Response:
        groups = agent_services.list_agent_groups(runtime_id, user=request.user)
        return Response(s.AgentGroupMemberSerializer(groups, many=True).data)

    @groups.mapping.post
    def add_group(self, request: Request, runtime_id: str) -> Response:
        serializer = self.get_serializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        entry = agent_services.add_agent_group(
            runtime_id,
            serializer.validated_data["group_id"],
            serializer.validated_data["can_manage"],
            user=request.user,
        )
        return Response(s.AgentGroupMemberSerializer(entry).data, status=201)

    @action(detail=True, methods=["delete"], url_path=r"groups/(?P<group_id>\d+)")
    def remove_group(self, request: Request, runtime_id: str, group_id: str) -> Response:
        agent_services.remove_agent_group(runtime_id, int(group_id), user=request.user)
        return Response(status=NO_CONTENT)

    def _with_permissions(self, request: Request, config: Any) -> dict[str, Any]:
        perms = async_to_sync(AgentService.get_object_permissions)(request.user, config)
        data = s.AgentSettingsSerializer(config).data
        if not perms.can_manage:
            data["system_prompt"] = ""
        return {**data, "permissions": s.ObjectPermissionsSerializer(perms).data}


class MemoryViewSet(ApiViewSet):
    """Memories (knowledge bases), their documents, and who they are shared with."""

    lookup_field = "memory_id"
    lookup_value_regex = ID
    serializer_classes = {
        "create": s.MemorySerializer,
        "update": s.MemorySerializer,
        "add_user": s.AddUserSerializer,
        "update_user": s.UpdateUserSerializer,
        "add_group": s.AddGroupSerializer,
    }

    def list(self, request: Request) -> Response:
        limit, offset = self.page(request)
        memories = memory_services.list_memories(user=request.user, limit=limit, offset=offset)
        return Response([self._with_permissions(request, m) for m in memories])

    def create(self, request: Request) -> Response:
        serializer = self.get_serializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        memory = memory_services.create_memory(**serializer.validated_data, user=request.user)
        return Response(s.MemoryOutSerializer(memory).data, status=201)

    def retrieve(self, request: Request, memory_id: str) -> Response:
        memory = memory_services.get_memory(memory_id, user=request.user)
        return Response(self._with_permissions(request, memory))

    def update(self, request: Request, memory_id: str) -> Response:
        serializer = self.get_serializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        data = serializer.validated_data
        memory = memory_services.update_memory(
            memory_id=memory_id,
            name=data["name"],
            description=data["description"],
            is_public=data["is_public"],
            user=request.user,
        )
        return Response(s.MemoryOutSerializer(memory).data)

    def destroy(self, request: Request, memory_id: str) -> Response:
        memory_services.delete_memory(memory_id, user=request.user)
        return Response(status=NO_CONTENT)

    # Not named `settings`: that would shadow APIView.settings.
    @action(detail=False, methods=["get"], url_path="settings")
    def upload_settings(self, request: Request) -> Response:
        from django_ai_sdk import files

        return Response(s.UploadSettingsSerializer(files.get_upload_settings()).data)

    @action(
        detail=False,
        methods=["get"],
        url_path=rf"source/(?P<entry_id>{ID})/(?P<chunk_id>{ID})",
    )
    def source(self, request: Request, entry_id: str, chunk_id: str) -> Response:
        content = memory_services.get_chunk_content(entry_id, chunk_id, user=request.user)
        if content is None:
            raise NotFound(f"Entry not found: {entry_id}")
        return Response({"content": content})

    @action(detail=False, methods=["get"], url_path="source/document")
    def source_document(self, request: Request) -> Response:
        """The original document behind a cited source, and the page of its quotes."""
        document, page = memory_services.get_source_document(
            request.query_params.get("entry_id", ""),
            request.query_params.getlist("quote"),
            user=request.user,
        )
        url = f"{request.path.rstrip('/')}/{document.id}/file/"
        return Response(
            {
                "id": str(document.id),
                "name": document.file_name,
                "url": url,
                "page": page,
                "page_url": f"{url}#page={page}"
                if page and document.file_extension.lower() == "pdf"
                else None,
            }
        )

    @action(
        detail=False,
        methods=["get"],
        url_path=rf"source/document/(?P<doc_id>{ID})/file",
    )
    def source_document_file(self, request: Request, doc_id: str) -> FileResponse:
        """The original file: a PDF in the browser's own PDF viewer, anything else
        downloads."""
        return source_file_response(doc_id, user=request.user)

    @action(
        detail=False,
        methods=["get"],
        url_path=rf"source/document/(?P<doc_id>{ID})/page/(?P<page>[0-9]+)",
    )
    def source_document_page(self, request: Request, doc_id: str, page: str) -> HttpResponse:
        """One page as a PNG, the cited passages (``?quote=``) marked; the
        ``X-Mark`` header says where."""
        return source_page_response(
            doc_id, int(page), request.query_params.getlist("quote"), user=request.user
        )

    @action(detail=True, methods=["get"])
    def documents(self, request: Request, memory_id: str) -> Response:
        limit, offset = self.page(request)
        docs = memory_services.list_documents(
            memory_id, user=request.user, limit=limit, offset=offset
        )
        return Response(s.DocumentSerializer(docs, many=True).data)

    @documents.mapping.post
    def upload_document(self, request: Request, memory_id: str) -> Response:
        uploaded = memory_services.upload_document(
            memory_id, request.FILES["file"], user=request.user
        )
        return Response(s.UploadResultSerializer(uploaded).data, status=202)

    @action(detail=True, methods=["get"], url_path=rf"documents/(?P<doc_id>{ID})")
    def document(self, request: Request, memory_id: str, doc_id: str) -> Response:
        doc = memory_services.get_document(memory_id, doc_id, user=request.user)
        return Response(s.DocumentSerializer(doc).data)

    @document.mapping.delete
    def delete_document(self, request: Request, memory_id: str, doc_id: str) -> Response:
        memory_services.delete_document(memory_id, doc_id, user=request.user)
        return Response(status=NO_CONTENT)

    @action(detail=True, methods=["get"], url_path=rf"documents/(?P<doc_id>{ID})/status")
    def document_status(self, request: Request, memory_id: str, doc_id: str) -> Response:
        status = memory_services.get_document_status(doc_id, user=request.user)
        return Response(s.DocumentStatusSerializer(status).data)

    @action(detail=True, methods=["post"], url_path=rf"documents/(?P<doc_id>{ID})/cancel")
    def cancel_document(self, request: Request, memory_id: str, doc_id: str) -> Response:
        status = memory_services.cancel_document(doc_id, user=request.user)
        return Response(s.DocumentStatusSerializer(status).data)

    @action(detail=False, methods=["get"], url_path=rf"tasks/(?P<task_id>{ID})/status")
    def task_status(self, request: Request, task_id: str) -> Response:
        status = memory_services.get_task_status(task_id, user=request.user)
        return Response(s.DocumentStatusSerializer(status).data)

    @action(detail=True, methods=["post"], url_path=rf"threads/(?P<thread_id>{ID})")
    def link_thread(self, request: Request, memory_id: str, thread_id: str) -> Response:
        memory_services.link_memory_to_thread(memory_id, thread_id, user=request.user)
        return Response(status=NO_CONTENT)

    @link_thread.mapping.delete
    def unlink_thread(self, request: Request, memory_id: str, thread_id: str) -> Response:
        memory_services.unlink_memory_from_thread(memory_id, thread_id, user=request.user)
        return Response(status=NO_CONTENT)

    @action(detail=True, methods=["get"])
    def users(self, request: Request, memory_id: str) -> Response:
        limit, offset = self.page(request)
        users = memory_services.list_memory_users(
            memory_id, user=request.user, limit=limit, offset=offset
        )
        return Response(s.MemoryMemberSerializer(users, many=True).data)

    @users.mapping.post
    def add_user(self, request: Request, memory_id: str) -> Response:
        serializer = self.get_serializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        entry = memory_services.add_memory_user(
            memory_id,
            serializer.validated_data["user_id"],
            serializer.validated_data["can_manage"],
            user=request.user,
        )
        return Response(s.MemoryMemberSerializer(entry).data, status=201)

    @action(detail=True, methods=["patch"], url_path=rf"users/(?P<user_id>{ID})")
    def update_user(self, request: Request, memory_id: str, user_id: str) -> Response:
        serializer = self.get_serializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        entry = memory_services.update_memory_user(
            memory_id,
            user_id,
            serializer.validated_data["can_manage"],
            user=request.user,
        )
        return Response(s.MemoryMemberSerializer(entry).data)

    @update_user.mapping.delete
    def remove_user(self, request: Request, memory_id: str, user_id: str) -> Response:
        memory_services.remove_memory_user(memory_id, user_id, user=request.user)
        return Response(status=NO_CONTENT)

    @action(detail=True, methods=["get"])
    def groups(self, request: Request, memory_id: str) -> Response:
        groups = memory_services.list_memory_groups(memory_id, user=request.user)
        return Response(s.MemoryGroupMemberSerializer(groups, many=True).data)

    @groups.mapping.post
    def add_group(self, request: Request, memory_id: str) -> Response:
        serializer = self.get_serializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        entry = memory_services.add_memory_group(
            memory_id,
            serializer.validated_data["group_id"],
            serializer.validated_data["can_manage"],
            user=request.user,
        )
        return Response(s.MemoryGroupMemberSerializer(entry).data, status=201)

    @action(detail=True, methods=["delete"], url_path=r"groups/(?P<group_id>\d+)")
    def remove_group(self, request: Request, memory_id: str, group_id: str) -> Response:
        memory_services.remove_memory_group(memory_id, int(group_id), user=request.user)
        return Response(status=NO_CONTENT)

    def _with_permissions(self, request: Request, memory: Any) -> dict[str, Any]:
        data = {
            **memory.model_dump(),
            "permissions": object_permissions.memory_permissions(request.user, memory.id),
        }
        return s.MemoryWithPermissionsSerializer(data).data


class WorkflowViewSet(ApiViewSet):
    """Stored workflow definitions and their runs.

    Only registered or stored workflows run, by key; a definition in a request never runs.
    """

    lookup_field = "workflow_id"
    lookup_value_regex = ID
    serializer_classes = {
        "create": s.WorkflowCreateSerializer,
        "partial_update": s.WorkflowUpdateSerializer,
        "start": s.WorkflowStartSerializer,
        "decide": s.WorkflowDecisionSerializer,
        "test_step": s.WorkflowStepTestSerializer,
        "pause_trigger": s.WorkflowTriggerPauseSerializer,
    }

    def list(self, request: Request) -> Response:
        limit, offset = self.page(request)
        active_only = request.query_params.get("active_only", "true").lower() not in (
            "false",
            "0",
        )
        records = workflow_services.list_workflows(
            user=request.user, active_only=active_only, limit=limit, offset=offset
        )
        return Response(s.WorkflowSerializer(records, many=True).data)

    def create(self, request: Request) -> Response:
        serializer = self.get_serializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        record = workflow_services.create_workflow(
            serializer.validated_data["name"],
            serializer.validated_data["workflow"],
            user=request.user,
            active=serializer.validated_data["active"],
        )
        return Response(s.WorkflowSerializer(record).data, status=201)

    def retrieve(self, request: Request, workflow_id: str) -> Response:
        record = workflow_services.get_workflow(workflow_id, user=request.user)
        return Response(s.WorkflowSerializer(record).data)

    def partial_update(self, request: Request, workflow_id: str) -> Response:
        serializer = self.get_serializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        data = serializer.validated_data
        record = workflow_services.update_workflow(
            workflow_id,
            user=request.user,
            name=data.get("name"),
            workflow=data.get("workflow"),
            active=data.get("active"),
        )
        return Response(s.WorkflowSerializer(record).data)

    def destroy(self, request: Request, workflow_id: str) -> Response:
        workflow_services.delete_workflow(workflow_id, user=request.user)
        return Response(status=NO_CONTENT)

    @action(detail=True, methods=["post"], url_path=rf"steps/(?P<step>{ID})/test")
    def test_step(self, request: Request, workflow_id: str, step: str) -> Response:
        serializer = self.get_serializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        data = serializer.validated_data
        return Response(
            workflow_services.test_workflow_step(
                workflow_id,
                step,
                user=request.user,
                workflow=data["definition"],
                inputs=data["inputs"],
                earlier=data["earlier"],
            )
        )

    @action(detail=False, methods=["get"], url_path="listeners")
    def list_listeners(self, request: Request) -> Response:
        return Response(workflow_services.list_workflow_listeners(user=request.user))

    @action(detail=False, methods=["post"], url_path=rf"(?P<key>{ID})/run")
    def start(self, request: Request, key: str) -> Response:
        serializer = self.get_serializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        run = workflow_services.start_workflow(
            key, inputs=serializer.validated_data["inputs"], user=request.user
        )
        return Response({"run_id": str(run.id), "status": run.status}, status=202)

    @action(detail=False, methods=["get"], url_path=rf"runs/(?P<run_id>{ID})")
    def workflow_run_by_id(self, request: Request, run_id: str) -> Response:
        """Get a run by id, e.g. to follow a run started by key."""
        return self._run_detail(request, run_id, None)

    @action(detail=False, methods=["post"], url_path=rf"runs/(?P<run_id>{ID})/resume")
    def resume(self, request: Request, run_id: str) -> Response:
        run = workflow_services.resume_workflow_run(run_id, user=request.user)
        return Response({"run_id": str(run.id), "status": run.status}, status=202)

    @action(detail=False, methods=["post"], url_path=rf"runs/(?P<run_id>{ID})/cancel")
    def cancel(self, request: Request, run_id: str) -> Response:
        run = workflow_services.cancel_workflow_run(run_id, user=request.user)
        return Response({"run_id": str(run.id), "status": run.status})

    @action(
        detail=False,
        methods=["post"],
        url_path=rf"runs/(?P<run_id>{ID})/steps/(?P<step>{ID})/decision",
    )
    def decide(self, request: Request, run_id: str, step: str) -> Response:
        """Approve or reject an approval step the run waits on. Not on a run that acts as you."""
        serializer = self.get_serializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        run = workflow_services.decide_workflow_step(
            run_id, step, user=request.user, **serializer.validated_data
        )
        return Response({"run_id": str(run.id), "status": run.status})

    @action(detail=False, methods=["get"], url_path="approvals")
    def list_approvals(self, request: Request) -> Response:
        return Response(workflow_services.list_workflow_approvals(user=request.user))

    @action(detail=False, methods=["get"], url_path="triggers")
    def triggers(self, request: Request) -> Response:
        triggers = workflow_services.list_workflow_triggers(user=request.user)
        return Response(s.WorkflowTriggerSerializer(triggers, many=True).data)

    @action(
        detail=False, methods=["post"], url_path=rf"triggers/(?P<key>{ID})/(?P<trigger>{ID})/pause"
    )
    def pause_trigger(self, request: Request, key: str, trigger: str) -> Response:
        serializer = self.get_serializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        workflow_services.set_workflow_trigger_paused(
            key, trigger, paused=serializer.validated_data["paused"], user=request.user
        )
        return Response(status=NO_CONTENT)

    @action(
        detail=False, methods=["post"], url_path=rf"triggers/(?P<key>{ID})/(?P<trigger>{ID})/fire"
    )
    def fire_trigger(self, request: Request, key: str, trigger: str) -> Response:
        workflow_services.fire_workflow_trigger(key, trigger, user=request.user)
        return Response(status=202)

    @action(detail=True, methods=["get"])
    def runs(self, request: Request, workflow_id: str) -> Response:
        limit, offset = self.page(request)
        runs = workflow_services.list_workflow_runs(
            workflow_id, user=request.user, limit=limit, offset=offset
        )
        return Response(s.WorkflowRunSerializer(runs, many=True).data)

    @action(detail=True, methods=["get"], url_path=rf"runs/(?P<run_id>{ID})")
    def run_detail(self, request: Request, workflow_id: str, run_id: str) -> Response:
        return self._run_detail(request, run_id, workflow_id)

    def _run_detail(self, request: Request, run_id: str, workflow_id: str | None) -> Response:
        run = workflow_services.get_workflow_run(run_id, user=request.user, workflow_id=workflow_id)
        if run is None:
            raise NotFound("Run not found")
        return Response(s.WorkflowRunDetailSerializer(run).data)


class IntegrationViewSet(ApiViewSet):
    """Integrations the caller may use, with live status; connect/complete/disconnect/reconnect.

    The OAuth callback is a plain Django view at a fixed URL:
    ``include("django_ai_sdk.integrations.mcp.urls")``.
    """

    lookup_field = "name"
    lookup_value_regex = ID
    serializer_classes = {
        "connect": s.IntegrationConnectSerializer,
        "complete": s.IntegrationCompleteSerializer,
    }

    def list(self, request: Request) -> Response:
        integrations = integration_services.list_integrations_for_user(request.user)
        return Response(s.IntegrationSerializer(integrations, many=True).data)

    @action(detail=True, methods=["post"])
    def connect(self, request: Request, name: str) -> Response:
        """Return the OAuth URL to navigate to, or store an api_key integration's key."""
        serializer = self.get_serializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        result = integration_services.connect_integration(
            name,
            request.user,
            request=request._request,
            redirect_uri=integration_services.get_oauth_callback_url(request._request, name),
            return_url=serializer.validated_data["return_url"],
            credential=serializer.validated_data.get("key"),
        )
        if result is None:
            raise NotFound("Unknown integration")
        return Response(
            {
                "redirect_url": result.get("redirect_url"),
                "connected": bool(result.get("connected")),
            }
        )

    @action(detail=True, methods=["post"])
    def complete(self, request: Request, name: str) -> Response:
        serializer = self.get_serializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        status = integration_services.complete_integration(
            name, request.user, request=request._request, **serializer.validated_data
        )
        if status is None:
            raise NotFound("Unknown integration")
        return Response({"status": status})

    @action(detail=True, methods=["post"])
    def disconnect(self, request: Request, name: str) -> Response:
        deleted = integration_services.disconnect_integration(name, request.user)
        if deleted is None:
            raise NotFound("Unknown integration")
        if not deleted:
            raise NotFound("Not connected")
        return Response(status=NO_CONTENT)

    @action(detail=True, methods=["post"])
    def reconnect(self, request: Request, name: str) -> Response:
        status = integration_services.reconnect_integration(name, request.user)
        if status is None:
            raise NotFound("Unknown integration")
        return Response({"status": status})


class MCPServerViewSet(ApiViewSet):
    """MCP servers the caller owns, and the shared ones, which only a superuser manages.

    Live status comes from the integrations list, not from here.
    """

    lookup_field = "name"
    lookup_value_regex = ID
    serializer_classes = {
        "create": s.MCPServerCreateSerializer,
        "partial_update": s.MCPServerUpdateSerializer,
    }

    def list(self, request: Request) -> Response:
        servers = mcp_server_services.list_mcp_servers(request.user)
        return Response([self._out(request, server) for server in servers])

    def create(self, request: Request) -> Response:
        serializer = self.get_serializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        server = mcp_server_services.create_mcp_server(
            cast("mcp_server_services.MCPServerCreateData", dict(serializer.validated_data)),
            request.user,
        )
        return Response(self._out(request, server), status=201)

    def retrieve(self, request: Request, name: str) -> Response:
        server = mcp_server_services.get_mcp_server(name, request.user)
        return Response(self._out(request, server))

    def partial_update(self, request: Request, name: str) -> Response:
        serializer = self.get_serializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        server = mcp_server_services.update_mcp_server(
            name,
            cast("mcp_server_services.MCPServerUpdateData", dict(serializer.validated_data)),
            request.user,
        )
        return Response(self._out(request, server))

    def destroy(self, request: Request, name: str) -> Response:
        mcp_server_services.delete_mcp_server(name, request.user)
        return Response(status=NO_CONTENT)

    def _out(self, request: Request, server: MCPServerConfig) -> dict[str, Any]:
        return MCPServerOut.from_server(server, request.user).model_dump(mode="json")


class OpenAPIIntegrationViewSet(ApiViewSet):
    """APIs the caller added by their OpenAPI spec, and the shared ones; a superuser shares them.

    Live status comes from the integrations list, not from here.
    """

    lookup_field = "name"
    lookup_value_regex = ID
    serializer_classes = {
        "create": s.OpenAPIIntegrationCreateSerializer,
        "partial_update": s.OpenAPIIntegrationUpdateSerializer,
        "preview": s.OpenAPISpecSerializer,
    }

    def list(self, request: Request) -> Response:
        configs = openapi_services.list_openapi_integrations(request.user)
        return Response([self._out(request, config) for config in configs])

    def create(self, request: Request) -> Response:
        serializer = self.get_serializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        config = openapi_services.create_openapi_integration(
            cast("openapi_services.OpenAPIIntegrationCreateData", dict(serializer.validated_data)),
            request.user,
        )
        return Response(self._out(request, config), status=201)

    @action(detail=False, methods=["post"])
    def preview(self, request: Request) -> Response:
        serializer = self.get_serializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        operations = openapi_services.preview_openapi_spec(
            serializer.validated_data["spec"], request.user
        )
        return Response([op.model_dump() for op in operations])

    def retrieve(self, request: Request, name: str) -> Response:
        config = openapi_services.get_openapi_integration(name, request.user)
        return Response(self._out(request, config))

    def partial_update(self, request: Request, name: str) -> Response:
        serializer = self.get_serializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        config = openapi_services.update_openapi_integration(
            name,
            cast("openapi_services.OpenAPIIntegrationUpdateData", dict(serializer.validated_data)),
            request.user,
        )
        return Response(self._out(request, config))

    def destroy(self, request: Request, name: str) -> Response:
        openapi_services.delete_openapi_integration(name, request.user)
        return Response(status=NO_CONTENT)

    def _out(self, request: Request, config: OpenAPIIntegrationConfig) -> dict[str, Any]:
        return OpenAPIIntegrationOut.from_config(config, request.user).model_dump(mode="json")
