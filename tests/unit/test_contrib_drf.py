import pytest

from django_ai_sdk.conversation.models import Thread

JSON = "application/json"


@pytest.mark.django_db
class TestThreads:
    def test_an_anonymous_caller_is_turned_away_by_the_project_settings(self, client):
        assert client.get("/drf/threads/").status_code == 403

    def test_an_unknown_thread_is_not_found_with_a_code(self, client, users):
        client.force_login(users[0])
        response = client.delete("/drf/threads/00000000-0000-0000-0000-000000000000/")
        assert response.status_code == 404
        assert response.json()["code"] == "not_found"

    def test_a_thread_is_created_listed_and_deleted(self, client, users, mock_agents_registry):
        client.force_login(users[0])
        created = client.post(
            "/drf/threads/", {"messages": [], "agent_id": "test-agent"}, content_type=JSON
        )
        assert created.status_code == 201, created.content
        thread_id = created.json()["thread_id"]

        assert [t["id"] for t in client.get("/drf/threads/").json()] == [thread_id]
        assert client.delete(f"/drf/threads/{thread_id}/").status_code == 204
        assert client.get("/drf/threads/").json() == []

    def test_the_list_names_where_each_thread_came_from(self, client, users, mock_agents_registry):
        client.force_login(users[0])
        created = client.post(
            "/drf/threads/", {"messages": [], "agent_id": "test-agent"}, content_type=JSON
        )
        webhook = Thread.objects.create(
            user=users[0], metadata={"created_via": "webhook", "integration": "telegram"}
        )
        workflow = Thread.objects.create(user=users[0], metadata={"source": "workflow"})

        threads = client.get("/drf/threads/").json()

        sources = {t["id"]: t["source"] for t in threads}
        assert sources == {
            created.json()["thread_id"]: "",
            str(webhook.id): "telegram",
            str(workflow.id): "workflow",
        }
        assert set(threads[0]) == {
            "id",
            "title",
            "agent_id",
            "model",
            "user_id",
            "created_at",
            "updated_at",
            "metadata",
            "message_count",
            "file_memory_id",
            "source",
        }

    def test_paging_follows_limit_offset_pagination(self, client, users):
        from unittest.mock import patch

        client.force_login(users[0])
        with patch("django_ai_sdk.storage.services.list_threads", return_value=[]) as list_threads:
            assert client.get("/drf/threads/?limit=lots").status_code == 200
            assert list_threads.call_args.kwargs["limit"] == 100
            client.get("/drf/threads/?limit=5000&offset=20")
            assert list_threads.call_args.kwargs == {
                "user": users[0],
                "limit": 100,
                "offset": 20,
            }

    def test_chat_is_mounted_next_to_the_viewsets(self, client, users):
        client.force_login(users[0])
        response = client.post("/drf/threads/nope/chat/", {"messages": []}, content_type=JSON)
        assert response.status_code == 404


@pytest.mark.django_db
class TestFileParts:
    def test_a_file_part_reaches_the_agent_intact(self, client, users, mock_agents_registry):
        from unittest.mock import AsyncMock

        agent = mock_agents_registry.get.return_value
        agent.run = AsyncMock(return_value="ok")
        agent.protocol_handler.to_chat_messages.return_value = []
        client.force_login(users[0])
        part = {"type": "file", "url": "data:image/png;base64,AA", "mediaType": "image/png"}
        body = {"messages": [{"role": "user", "parts": [{"type": "text", "text": "hi"}, part]}]}

        response = client.post("/drf/agents/test-agent/run/", body, content_type=JSON)

        assert response.status_code == 200, response.content
        (messages,) = agent.protocol_handler.to_chat_messages.call_args.args
        file_part = messages[0].parts[1]
        assert (file_part.url, file_part.media_type) == (part["url"], "image/png")

    def test_part_keys_stay_camel_case_on_the_wire(self):
        from django_ai_sdk.contrib.drf.serializers import MessagePartSerializer

        bad = MessagePartSerializer(data={"type": "file", "mediaType": ["not", "a", "string"]})
        assert not bad.is_valid()
        assert "mediaType" in bad.errors

        out = MessagePartSerializer({"type": "file", "media_type": "image/png"}).data
        assert out["mediaType"] == "image/png" and "media_type" not in out


@pytest.mark.django_db
class TestAgents:
    def test_an_unknown_agent_is_not_found(self, client, users):
        client.force_login(users[0])
        assert client.get("/drf/agents/nope/").status_code == 404

    def test_the_runtime_agent_registries_are_listed(self, client, users):
        client.force_login(users[0])
        assert client.get("/drf/runtime-agents/bases/").status_code == 200
        assert client.get("/drf/runtime-agents/tools/").status_code == 200


class TestErrorHandler:
    def test_drf_own_errors_keep_drf_handling(self):
        from rest_framework.exceptions import NotFound

        from django_ai_sdk.contrib.drf import exception_handler

        response = exception_handler(NotFound(), {})
        assert response.status_code == 404
        assert "detail" in response.data

    def test_a_service_error_gets_a_code(self):
        from django_ai_sdk.contrib.drf import exception_handler
        from django_ai_sdk.permissions import PermissionDenied

        response = exception_handler(PermissionDenied("no"), {})
        assert response.status_code == 403
        assert response.data["code"] == "permission_denied"


def _pairs():
    from django_ai_sdk.agents.services import AgentSummary
    from django_ai_sdk.contrib.drf import serializers as s
    from django_ai_sdk.integrations.schemas import AgentIntegrationStatus, IntegrationOut
    from django_ai_sdk.memories import schemas as m
    from django_ai_sdk.permissions import ObjectPermissions
    from django_ai_sdk.storage.schemas import ThreadInfo
    from django_ai_sdk.tracing.schemas import TokenUsage, TraceOut
    from django_ai_sdk.views import schemas as v
    from django_ai_sdk.workflows import schemas as w

    return [
        (s.ThreadSerializer, ThreadInfo),
        (s.MemoryOutSerializer, m.MemoryOut),
        (s.DocumentSerializer, m.DocumentOut),
        (s.DocumentStatusSerializer, m.DocumentStatusOut),
        (s.UploadResultSerializer, m.DocumentUploadResponse),
        (s.ThreadMemorySerializer, m.ThreadMemoryOut),
        (s.MemoryMemberSerializer, m.MemoryUserOut),
        (s.MemoryGroupMemberSerializer, m.MemoryGroupOut),
        (s.TraceSerializer, TraceOut),
        (s.TokenUsageSerializer, TokenUsage),
        (s.IntegrationSerializer, IntegrationOut),
        (s.AgentIntegrationStatusSerializer, AgentIntegrationStatus),
        (s.ObjectPermissionsSerializer, ObjectPermissions),
        (s.AgentSummarySerializer, AgentSummary),
        (s.ChatRequestSerializer, v.ChatRequest),
        (s.MessagePartSerializer, v.MessagePart),
        (s.RateMessageSerializer, v.RateMessagePayload),
        (s.ThreadUpdateSerializer, v.PatchThreadPayload),
        (s.MemorySerializer, v.MemoryIn),
        (s.BulkConnectSerializer, v.BulkConnectMemoriesIn),
        (s.ToggleActiveSerializer, v.ToggleMemoryActiveIn),
        (s.AddUserSerializer, v.AddMemoryUserIn),
        (s.AddUserSerializer, v.AddAgentUserIn),
        (s.UpdateUserSerializer, v.UpdateMemoryUserIn),
        (s.AddGroupSerializer, v.AddMemoryGroupIn),
        (s.RuntimeAgentCreateSerializer, v.AgentSettingsCreateIn),
        (s.RuntimeAgentUpdateSerializer, v.AgentSettingsUpdateIn),
        (s.WorkflowCreateSerializer, w.WorkflowCreateRequest),
        (s.WorkflowUpdateSerializer, w.WorkflowUpdateRequest),
        (s.WorkflowStartSerializer, w.WorkflowStartRequest),
    ]


@pytest.mark.parametrize(("serializer", "model"), _pairs(), ids=lambda x: x.__name__)
def test_serializers_mirror_the_sdk_models(serializer, model):
    fields = getattr(model, "model_fields", None) or model.__annotations__
    assert set(serializer().fields) == set(fields)
    for field, wire in getattr(serializer, "WIRE_NAMES", {}).items():
        assert model.model_fields[field].alias == wire
