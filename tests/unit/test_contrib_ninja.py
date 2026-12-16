import json

import pytest
from ninja import NinjaAPI

from django_ai_sdk.contrib import ninja as ai_sdk_routers
from django_ai_sdk.conversation.models import Thread
from tests.urls import api

MOUNTS = {"ninja": "/api/workflows/", "drf": "/drf/workflows/"}
VALID = {"name": "acl-wf", "steps": [{"name": "result", "agent_id": "a"}]}
NO_STEPS = {"name": "empty-wf", "steps": []}


def post_json(client, url, body):
    return client.post(url, data=json.dumps(body), content_type="application/json")


@pytest.fixture(params=list(MOUNTS.values()), ids=list(MOUNTS))
def workflows(request):
    return request.param


def created_id(client, workflows, name="acl-wf"):
    response = post_json(client, workflows, {"name": name, "workflow": VALID})
    assert response.status_code == 201, response.content
    return response.json()["id"]


class TestRouterFactories:
    def test_every_router_builds_a_valid_openapi_schema(self):
        assert "/api/threads/" in api.get_openapi_schema()["paths"]

    def test_operation_ids_are_the_function_names(self):
        ops = api.get_openapi_schema()["paths"]["/api/threads/"]
        assert {ops["get"]["operationId"], ops["post"]["operationId"]} == {
            "list_threads",
            "create_thread",
        }

    @pytest.mark.parametrize(
        "path", ["/api/memories/{memory_id}/documents", "/api/memories/thread/{thread_id}/files"]
    )
    def test_uploads_take_a_multipart_file(self, path):
        body = api.get_openapi_schema()["paths"][path]["post"]["requestBody"]
        assert "file" in body["content"]["multipart/form-data"]["schema"]["properties"]

    def test_a_router_can_be_mounted_on_a_second_api(self):
        other = NinjaAPI(urls_namespace="second")
        other.add_router("/", ai_sdk_routers.get_threads_router())
        assert "/threads/" in other.get_openapi_schema(path_prefix="")["paths"]

    def test_excluded_endpoints_are_left_out(self):
        other = NinjaAPI(urls_namespace="trimmed")
        other.add_router("/", ai_sdk_routers.get_threads_router(exclude={"delete_all_threads"}))
        methods = other.get_openapi_schema(path_prefix="")["paths"]["/threads/"]
        assert "delete" not in methods and "get" in methods

    def test_a_misspelt_exclude_fails_loudly(self):
        with pytest.raises(ValueError, match="delete_all_thread"):
            ai_sdk_routers.get_threads_router(exclude={"delete_all_thread"})


@pytest.mark.django_db(transaction=True)
class TestThreads:
    def test_an_anonymous_caller_is_turned_away(self, client):
        assert client.get("/api/threads/").status_code == 401

    def test_an_unknown_thread_is_not_found_with_a_code(self, client, users):
        client.force_login(users[0])
        response = client.delete("/api/threads/00000000-0000-0000-0000-000000000000/")
        assert response.status_code == 404
        assert response.json()["code"] == "not_found"

    def test_pages_are_bounded(self, client, users):
        client.force_login(users[0])
        assert client.get("/api/threads/?limit=100").status_code == 200
        assert client.get("/api/threads/?limit=101").status_code == 422
        assert client.get("/api/threads/?offset=-1").status_code == 422

    def test_a_thread_is_created_listed_and_deleted(self, client, users, mock_agents_registry):
        client.force_login(users[0])
        created = post_json(client, "/api/threads/", {"messages": [], "agent_id": "test-agent"})
        assert created.status_code == 200, created.content
        thread_id = created.json()["thread_id"]

        assert [t["id"] for t in client.get("/api/threads/").json()["threads"]] == [thread_id]

        assert client.delete(f"/api/threads/{thread_id}/").status_code == 200
        assert client.get("/api/threads/").json()["threads"] == []

    def test_the_list_names_where_each_thread_came_from(self, client, users, mock_agents_registry):
        client.force_login(users[0])
        chat_id = post_json(client, "/api/threads/", {"messages": [], "agent_id": "test-agent"})
        webhook = Thread.objects.create(
            user=users[0], metadata={"created_via": "webhook", "integration": "telegram"}
        )
        workflow = Thread.objects.create(user=users[0], metadata={"source": "workflow"})

        threads = client.get("/api/threads/").json()["threads"]

        sources = {t["id"]: t["source"] for t in threads}
        assert sources == {
            chat_id.json()["thread_id"]: "",
            str(webhook.id): "telegram",
            str(workflow.id): "workflow",
        }
        assert set(threads[0]) == {
            "id",
            "title",
            "agent_id",
            "created_at",
            "updated_at",
            "message_count",
            "source",
        }


@pytest.mark.django_db(transaction=True)
class TestAgents:
    def test_reindexing_is_refused_to_anonymous_callers(self, client):
        assert client.post("/api/agents/anything/reindex/").status_code == 401

    def test_an_unknown_agent_is_not_found(self, client, users):
        client.force_login(users[0])
        assert client.get("/api/agents/nope/").status_code == 404


@pytest.mark.django_db(transaction=True)
class TestWorkflowAccess:
    def test_an_author_creates_and_reads_back_their_own(self, client, users, workflows):
        client.force_login(users[0])
        workflow_id = created_id(client, workflows)

        assert client.get(f"{workflows}{workflow_id}/").status_code == 200
        assert [w["id"] for w in client.get(workflows).json()] == [workflow_id]

    def test_without_the_manage_permission_a_workflow_is_absent(self, client, users, workflows):
        owner, stranger, staff = users
        client.force_login(owner)
        workflow_id = created_id(client, workflows)

        for user in (stranger, staff):
            client.force_login(user)
            assert client.get(f"{workflows}{workflow_id}/").status_code == 404
            assert client.delete(f"{workflows}{workflow_id}/").status_code == 404
            patch = client.patch(
                f"{workflows}{workflow_id}/",
                data=json.dumps({"name": "stolen"}),
                content_type="application/json",
            )
            assert patch.status_code == 404
            assert client.get(workflows).status_code == 403
            assert post_json(client, workflows, {"name": "x", "workflow": VALID}).status_code == 403

    def test_a_signed_in_user_runs_a_stored_workflow(self, client, users, workflows):
        from unittest.mock import patch

        owner, stranger, _ = users
        client.force_login(owner)
        workflow_id = created_id(client, workflows)

        client.force_login(stranger)
        with patch("django_ai_sdk.workflows.runs.requeue"):
            response = post_json(client, f"{workflows}acl-wf/run/", {"inputs": {}})

        assert response.status_code == 202
        runs = client.get(f"{workflows}{workflow_id}/runs/").json()
        assert [(r["id"], r["workflow_key"]) for r in runs] == [
            (response.json()["run_id"], "acl-wf")
        ]
        detail = client.get(f"{workflows}{workflow_id}/runs/{runs[0]['id']}/").json()
        assert detail["workflow_key"] == "acl-wf"

    def test_a_failed_run_resumes_and_a_pending_one_does_not(
        self, client, users, workflows, django_capture_on_commit_callbacks
    ):
        from unittest.mock import patch

        from django_ai_sdk.workflows.models import WorkflowRun

        client.force_login(users[0])
        created_id(client, workflows)
        with (
            patch("django_ai_sdk.workflows.runs.requeue") as enqueue,
            django_capture_on_commit_callbacks(execute=True),
        ):
            run_id = post_json(client, f"{workflows}acl-wf/run/", {"inputs": {}}).json()["run_id"]
            refused = post_json(client, f"{workflows}runs/{run_id}/resume/", {})
            WorkflowRun.objects.filter(id=run_id).update(status=WorkflowRun.Status.FAILED)
            resumed = post_json(client, f"{workflows}runs/{run_id}/resume/", {})

        assert refused.status_code == 400
        assert resumed.status_code == 202
        assert resumed.json() == {"run_id": run_id, "status": "pending"}
        assert enqueue.call_count == 2

    def test_a_stranger_cannot_resume_a_run(self, client, users, workflows):
        from unittest.mock import patch

        from django_ai_sdk.workflows.models import WorkflowRun

        owner, stranger, _ = users
        client.force_login(owner)
        created_id(client, workflows)
        with patch("django_ai_sdk.workflows.runs.requeue"):
            run_id = post_json(client, f"{workflows}acl-wf/run/", {"inputs": {}}).json()["run_id"]
        WorkflowRun.objects.filter(id=run_id).update(status=WorkflowRun.Status.FAILED)

        client.force_login(stranger)
        assert post_json(client, f"{workflows}runs/{run_id}/resume/", {}).status_code == 404

    def test_the_listeners_are_listed_only_to_a_workflow_manager(self, client, users, workflows):
        owner, stranger, _ = users
        client.force_login(owner)
        assert client.get(f"{workflows}listeners/").json() == []
        client.force_login(stranger)
        assert client.get(f"{workflows}listeners/").status_code == 403

    def test_an_unknown_key_does_not_run(self, client, users, workflows):
        client.force_login(users[0])

        assert post_json(client, f"{workflows}no-such-workflow/run/", {}).status_code == 404

    def test_a_definition_sent_in_a_request_is_never_run(self, client, users, workflows):
        from django_ai_sdk.workflows.models import WorkflowRun

        client.force_login(users[0])
        before = WorkflowRun.objects.count()

        response = post_json(client, f"{workflows}run/", {"workflow": VALID, "inputs": {}})

        assert response.status_code in (404, 405)
        assert WorkflowRun.objects.count() == before

    def test_a_definition_with_no_steps_is_a_bad_request(self, client, users, workflows):
        client.force_login(users[0])

        response = post_json(client, workflows, {"name": "empty", "workflow": NO_STEPS})

        assert response.status_code == 400
        assert response.json()["code"] == "invalid_request"

    def test_a_run_of_an_unknown_workflow_is_absent(self, client, users, workflows):
        client.force_login(users[0])

        response = post_json(
            client, f"{workflows}00000000-0000-0000-0000-000000000000/run/", {"inputs": {}}
        )

        assert response.status_code == 404


DRAFT = {
    "name": "draft-wf",
    "title": "Reply to a customer",
    "steps": [
        {"name": "draft", "title": "Draft the reply"},
        {"type": "approval", "name": "gate", "requires": ["draft"]},
    ],
}


def patch_json(client, url, body):
    return client.patch(url, data=json.dumps(body), content_type="application/json")


@pytest.mark.django_db(transaction=True)
class TestWorkflowDrafts:
    def test_a_draft_saves_switched_off_with_what_it_still_needs(self, client, users, workflows):
        client.force_login(users[0])

        response = post_json(client, workflows, {"name": "Draft", "workflow": DRAFT})

        assert response.status_code == 201, response.content
        body = response.json()
        assert (body["active"], body["ready"], body["title"]) == (
            False,
            False,
            "Reply to a customer",
        )
        assert [(i["step"], i["field"], i["code"]) for i in body["issues"]] == [
            ("draft", "agent_id", "needs_agent"),
            ("gate", "config.prompt", "needs_question"),
        ]
        assert body["definition"]["steps"][0]["title"] == "Draft the reply"

    def test_a_finished_workflow_reads_as_ready(self, client, users, workflows):
        client.force_login(users[0])
        workflow_id = created_id(client, workflows)

        body = client.get(f"{workflows}{workflow_id}/").json()

        assert (body["active"], body["ready"], body["issues"], body["title"]) == (
            True,
            True,
            [],
            "",
        )

    def test_switching_on_or_running_a_draft_is_a_conflict(self, client, users, workflows):
        client.force_login(users[0])
        workflow_id = post_json(client, workflows, {"name": "Draft", "workflow": DRAFT}).json()[
            "id"
        ]

        switched = patch_json(client, f"{workflows}{workflow_id}/", {"active": True})
        run = post_json(client, f"{workflows}draft/run/", {"inputs": {}})

        assert switched.status_code == 409
        assert switched.json()["code"] == "conflict"
        assert "needs an agent" in switched.json()["message"]
        assert run.status_code == 409
        assert "cannot run" in run.json()["message"]

    def test_switched_off_workflows_are_listed_on_request(self, client, users, workflows):
        client.force_login(users[0])
        live = created_id(client, workflows)
        draft = post_json(client, workflows, {"name": "Draft", "workflow": DRAFT}).json()["id"]

        default = [w["id"] for w in client.get(workflows).json()]
        everything = [w["id"] for w in client.get(f"{workflows}?active_only=false").json()]

        assert default == [live]
        assert sorted(everything) == sorted([live, draft])


@pytest.mark.django_db(transaction=True)
class TestWorkflowApprovals:
    def test_an_approver_sees_the_waiting_step_and_the_starter_does_not(
        self, client, users, workflows
    ):
        from django.utils import timezone

        from django_ai_sdk.workflows.models import StepRun, Workflow, WorkflowRun
        from tests.factories.db import VIEW_WORKFLOW_RUNS, grant

        owner, approver, _ = users
        grant(approver, "django_ai_sdk_workflows.approve_steprun", VIEW_WORKFLOW_RUNS)
        record = Workflow.objects.create(name="Gate", definition=VALID)
        run = WorkflowRun.objects.create(
            workflow=record,
            workflow_key=record.slug,
            workflow_definition={**VALID, "title": "Gated"},
            user=owner,
            started_by=owner,
            status=WorkflowRun.Status.RUNNING,
            task_id="task-1",
        )
        StepRun.objects.create(
            run=run,
            sequence=0,
            step_name="gate",
            status="waiting",
            detail="Send it?",
            started_at=timezone.now(),
        )

        client.force_login(approver)
        items = client.get(f"{workflows}approvals/").json()
        client.force_login(owner)
        own = client.get(f"{workflows}approvals/").json()

        assert [(i["run_id"], i["step"], i["question"], i["workflow_title"]) for i in items] == [
            (str(run.pk), "gate", "Send it?", "Gated")
        ]
        assert items[0]["started_by"] == "owner@example.com"
        assert own == []
