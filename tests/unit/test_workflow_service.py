from __future__ import annotations

from unittest.mock import patch
from uuid import uuid4

import pytest
from django_ai_sdk.permissions import PermissionDenied
from django_ai_sdk.workflows.registry import definition_of
from django_ai_sdk.workflows.schemas import FieldDefinition, StepDefinition, WorkflowDefinition
from django_ai_sdk.workflows.services import WorkflowService
from tests.mocks.workflow import ENQUEUE


@pytest.fixture
async def author():
    from tests.factories.db import MANAGE_WORKFLOWS, UserFactory, agrant

    return await agrant(await UserFactory.acreate(), MANAGE_WORKFLOWS)


def make_definition(agent_id="asst-1", step_name="result"):
    return WorkflowDefinition(
        name="test-workflow",
        steps=[StepDefinition(name=step_name, agent_id=agent_id)],
    )


# transaction=True: an async ORM write is not rolled back by plain django_db.
@pytest.mark.django_db(transaction=True)
@pytest.mark.asyncio
class TestWorkflowServiceCRUD:
    async def test_create_stores_definition(self, author):
        definition = make_definition()
        record = await WorkflowService.create("My Workflow", definition, user=author)

        assert record.name == "My Workflow"
        assert record.slug == "my-workflow"
        assert record.definition == {**definition.model_dump(), "name": "my-workflow"}
        assert definition_of(record).name == "my-workflow"
        assert record.active is True

    async def test_the_author_is_recorded_as_the_creator(self, author):
        record = await WorkflowService.create("WF", make_definition(), user=author)

        assert record.created_by_id == author.pk

    async def test_get_returns_record(self, author):
        definition = make_definition()
        created = await WorkflowService.create("WF", definition, user=author)
        fetched = await WorkflowService.get(str(created.id), user=author)
        assert str(fetched.id) == str(created.id)

    async def test_get_raises_for_unknown_id(self, author):
        from django_ai_sdk.workflows.models import Workflow

        with pytest.raises(Workflow.DoesNotExist):
            await WorkflowService.get(str(uuid4()), user=author)

    async def test_update_name(self, author):
        definition = make_definition()
        record = await WorkflowService.create("Old Name", definition, user=author)
        updated = await WorkflowService.update(str(record.id), user=author, name="New Name")
        assert updated.name == "New Name"

    async def test_update_definition(self, author):
        old_def = make_definition(step_name="old")
        record = await WorkflowService.create("WF", old_def, user=author)

        new_def = make_definition(step_name="new")
        updated = await WorkflowService.update(str(record.id), user=author, workflow=new_def)
        assert updated.definition["steps"][0]["name"] == "new"

    async def test_whoever_changes_the_steps_is_who_its_runs_act_as(self, author):
        from tests.factories.db import MANAGE_WORKFLOWS, UserFactory, agrant

        record = await WorkflowService.create("WF", make_definition(), user=author)
        other = await agrant(await UserFactory.acreate(), MANAGE_WORKFLOWS)
        renamed = await WorkflowService.update(str(record.id), user=other, name="Renamed")
        assert renamed.created_by_id == author.pk
        edited = await WorkflowService.update(
            str(record.id), user=other, workflow=make_definition(step_name="mine")
        )
        assert edited.created_by_id == other.pk

    async def test_whoever_switches_it_back_on_is_who_its_runs_act_as(self, author):
        from tests.factories.db import MANAGE_WORKFLOWS, UserFactory, agrant

        record = await WorkflowService.create("WF", make_definition(), user=author)
        await WorkflowService.update(str(record.id), user=author, active=False)
        other = await agrant(await UserFactory.acreate(), MANAGE_WORKFLOWS)
        still_off = await WorkflowService.update(str(record.id), user=other, active=False)
        assert still_off.created_by_id == author.pk
        switched_on = await WorkflowService.update(str(record.id), user=other, active=True)
        assert switched_on.created_by_id == other.pk

    async def test_two_workflows_with_one_name_get_two_slugs(self, author):
        from django_ai_sdk.workflows.models import Workflow

        first = await WorkflowService.create("Same", make_definition(), user=author)
        with patch.object(Workflow, "_unique_slug", side_effect=["same", "same-2"]):
            second = await WorkflowService.create("Same", make_definition(), user=author)
        assert (first.slug, second.slug) == ("same", "same-2")

    async def test_update_active_flag(self, author):
        definition = make_definition()
        record = await WorkflowService.create("WF", definition, user=author)
        updated = await WorkflowService.update(str(record.id), user=author, active=False)
        assert updated.active is False

    async def test_delete_removes_record(self, author):
        from django_ai_sdk.workflows.models import Workflow

        definition = make_definition()
        record = await WorkflowService.create("WF", definition, user=author)
        await WorkflowService.delete(str(record.id), user=author)

        with pytest.raises(Workflow.DoesNotExist):
            await WorkflowService.get(str(record.id), user=author)

    async def test_list_workflows_active_only(self, author):
        definition = make_definition()
        active = await WorkflowService.create("Active", definition, user=author)
        inactive = await WorkflowService.create("Inactive", definition, user=author)
        await WorkflowService.update(str(inactive.id), user=author, active=False)

        records = await WorkflowService.list_workflows(user=author, active_only=True)
        ids = [str(r.id) for r in records]
        assert str(active.id) in ids
        assert str(inactive.id) not in ids

    async def test_list_workflows_all(self, author):
        definition = make_definition()
        active = await WorkflowService.create("Active", definition, user=author)
        inactive = await WorkflowService.create("Inactive", definition, user=author)
        await WorkflowService.update(str(inactive.id), user=author, active=False)

        records = await WorkflowService.list_workflows(user=author, active_only=False)
        ids = [str(r.id) for r in records]
        assert str(active.id) in ids
        assert str(inactive.id) in ids

    async def test_list_workflows_limit_none_returns_all(self, author):
        definition = make_definition()
        baseline = len(await WorkflowService.list_workflows(user=author, limit=None))
        for i in range(150):
            await WorkflowService.create(f"WF {i}", definition, user=author)

        assert len(await WorkflowService.list_workflows(user=author)) == 100
        assert len(await WorkflowService.list_workflows(user=author, limit=None)) == baseline + 150

    async def test_list_runs_limit_none_returns_all(self, author):
        from django_ai_sdk.workflows.models import WorkflowRun

        definition = make_definition()
        record = await WorkflowService.create("WF", definition, user=author)
        for _ in range(60):
            await WorkflowRun.objects.acreate(workflow=record, user_id=author.pk)

        assert len(await WorkflowService.list_runs(str(record.id), user=author)) == 50
        assert (
            len(await WorkflowService.list_runs(str(record.id), user=author, limit=None)) == 60
        )


@pytest.mark.django_db(transaction=True)
@pytest.mark.asyncio
class TestWorkflowServiceStart:
    async def test_a_stored_workflow_starts_by_its_slug(self, author):
        record = await WorkflowService.create("WF", make_definition(), user=author)

        with patch(ENQUEUE) as enqueue:
            run = await WorkflowService.start(record.slug, user=author)

        assert run.status == "pending"
        assert str(run.workflow_id) == str(record.id)
        assert run.workflow_key == record.slug
        enqueue.assert_called_once_with(str(run.id))

    async def test_an_inactive_workflow_does_not_start(self, author):
        from django_ai_sdk.workflows.models import Workflow

        record = await WorkflowService.create("WF", make_definition(), user=author)
        await WorkflowService.update(str(record.id), user=author, active=False)

        with pytest.raises(Workflow.DoesNotExist):
            await WorkflowService.start(record.slug, user=author)

    async def test_an_unknown_key_does_not_start(self, author):
        from django_ai_sdk.workflows.models import Workflow

        with pytest.raises(Workflow.DoesNotExist):
            await WorkflowService.start("no-such-workflow", user=author)

    async def test_a_registered_workflow_starts_by_its_name_before_a_stored_one(self, author):
        from django_ai_sdk.workflows.registry import register_workflow, reset_registry

        await WorkflowService.create("Test workflow", make_definition(), user=author)
        register_workflow(make_definition(step_name="declared"))
        try:
            with patch(ENQUEUE):
                run = await WorkflowService.start("test-workflow", user=author)
        finally:
            reset_registry()

        assert run.workflow_id is None
        assert run.workflow_key == "test-workflow"
        assert run.workflow_definition["steps"][0]["name"] == "declared"

    async def test_inputs_are_checked_when_it_starts(self, author):
        definition = WorkflowDefinition(
            name="needs-topic",
            input_fields={"topic": FieldDefinition()},
            steps=[StepDefinition(name="result", agent_id="asst-1")],
        )
        record = await WorkflowService.create("Needs topic", definition, user=author)

        with patch(ENQUEUE) as enqueue, pytest.raises(ValueError, match="missing"):
            await WorkflowService.start(record.slug, user=author, inputs={})
        enqueue.assert_not_called()

    async def test_only_the_declared_inputs_are_stored(self, author):
        definition = WorkflowDefinition(
            name="needs-topic",
            input_fields={"topic": FieldDefinition()},
            steps=[StepDefinition(name="result", agent_id="asst-1")],
        )
        record = await WorkflowService.create("Needs topic", definition, user=author)

        with patch(ENQUEUE):
            run = await WorkflowService.start(
                record.slug, user=author, inputs={"topic": "x", "secret": "s3cret"}
            )

        assert run.inputs == {"topic": "x"}

    async def test_a_stored_workflow_that_no_longer_compiles_is_a_bad_request(self, author):
        from django_ai_sdk.workflows.models import Workflow

        record = await WorkflowService.create("WF", make_definition(), user=author)
        broken = {**record.definition, "steps": [{"name": "x", "type": "gone"}]}
        await Workflow.objects.filter(pk=record.pk).aupdate(definition=broken)

        with patch(ENQUEUE) as enqueue, pytest.raises(ValueError, match="cannot run"):
            await WorkflowService.start(record.slug, user=author)
        enqueue.assert_not_called()


@pytest.mark.django_db(transaction=True)
@pytest.mark.asyncio
class TestWorkflowServiceListRunnable:
    async def test_declared_and_active_stored_workflows_are_listed_by_name(self, author):
        from django_ai_sdk.workflows.registry import register_workflow, reset_registry

        stored = await WorkflowService.create("Stored", make_definition(), user=author)
        inactive = await WorkflowService.create("Off", make_definition(), user=author)
        await WorkflowService.update(str(inactive.id), user=author, active=False)
        register_workflow(WorkflowDefinition(name="declared", steps=make_definition().steps))
        try:
            runnable = await WorkflowService.list_runnable(user=author)
        finally:
            reset_registry()

        assert sorted(runnable) == sorted(["declared", stored.slug])
        assert runnable[stored.slug].name == stored.slug

    async def test_a_declared_name_wins_over_a_stored_one_as_in_start(self, author):
        from django_ai_sdk.workflows.registry import register_workflow, reset_registry

        await WorkflowService.create("Test workflow", make_definition(), user=author)
        register_workflow(make_definition(step_name="declared"))
        try:
            runnable = await WorkflowService.list_runnable(user=author)
        finally:
            reset_registry()

        assert runnable["test-workflow"].steps[0].name == "declared"

    async def test_a_stored_workflow_that_no_longer_compiles_is_logged_and_left_out(
        self, author, caplog
    ):
        from django_ai_sdk.workflows.models import Workflow

        record = await WorkflowService.create("WF", make_definition(), user=author)
        broken = {**record.definition, "steps": [{"name": "x", "type": "gone"}]}
        await Workflow.objects.filter(pk=record.pk).aupdate(definition=broken)

        assert await WorkflowService.list_runnable(user=author) == {}
        assert record.slug in caplog.text

    async def test_a_row_the_user_may_not_run_is_left_out(self, author):
        kept = await WorkflowService.create("Kept", make_definition(), user=author)
        hidden = await WorkflowService.create("Hidden", make_definition(), user=author)
        original = WorkflowService.has_perms.__func__

        async def deny_hidden(cls, user, operation, *, obj=None, raise_on_deny=True):
            if obj is not None and obj.slug == hidden.slug:
                return False
            return await original(cls, user, operation, obj=obj, raise_on_deny=raise_on_deny)

        with patch.object(WorkflowService, "has_perms", classmethod(deny_hidden)):
            runnable = await WorkflowService.list_runnable(user=author)

        assert list(runnable) == [kept.slug]

    async def test_a_user_who_may_not_run_workflows_is_refused(self):
        from django.contrib.auth.models import AnonymousUser

        with pytest.raises(PermissionDenied):
            await WorkflowService.list_runnable(user=AnonymousUser())


@pytest.mark.django_db(transaction=True)
@pytest.mark.asyncio
class TestWorkflowServiceResume:
    async def _run(self, author, status):
        from django_ai_sdk.workflows.models import WorkflowRun

        record = await WorkflowService.create("WF", make_definition(), user=author)
        with patch(ENQUEUE):
            run = await WorkflowService.start(record.slug, user=author)
        await WorkflowRun.objects.filter(pk=run.pk).aupdate(status=status, error="it broke")
        return run

    @pytest.mark.parametrize("status", ["failed", "cancelled"])
    async def test_a_stopped_run_is_queued_again(self, author, status):
        run = await self._run(author, status)

        with patch(ENQUEUE) as enqueue:
            resumed = await WorkflowService.resume(str(run.id), user=author)

        assert (resumed.status, resumed.error) == ("pending", "")
        enqueue.assert_called_once_with(str(run.id))

    async def test_a_resumed_run_waits_for_a_new_queue_entry(self, author):
        from django_ai_sdk.workflows.models import WorkflowRun

        run = await self._run(author, "failed")
        await WorkflowRun.objects.filter(pk=run.pk).aupdate(task_id="old-task")

        with patch(ENQUEUE):
            resumed = await WorkflowService.resume(str(run.id), user=author)

        assert resumed.task_id is None

    async def test_a_run_of_a_deactivated_workflow_does_not_resume(self, author):
        run = await self._run(author, "failed")
        await WorkflowService.update(str(run.workflow_id), user=author, active=False)

        with patch(ENQUEUE) as enqueue, pytest.raises(ValueError, match="no longer runs"):
            await WorkflowService.resume(str(run.id), user=author)
        enqueue.assert_not_called()

    async def test_a_run_from_before_an_edit_does_not_resume(self, author):
        run = await self._run(author, "failed")
        await WorkflowService.update(
            str(run.workflow_id), user=author, workflow=make_definition(step_name="gated")
        )

        with patch(ENQUEUE) as enqueue, pytest.raises(ValueError, match="changed since"):
            await WorkflowService.resume(str(run.id), user=author)
        enqueue.assert_not_called()

    async def test_a_rename_does_not_stop_a_resume(self, author):
        run = await self._run(author, "failed")
        await WorkflowService.update(str(run.workflow_id), user=author, name="Renamed")

        with patch(ENQUEUE):
            resumed = await WorkflowService.resume(str(run.id), user=author)
        assert resumed.status == "pending"

    @pytest.mark.parametrize("status", ["pending", "running", "completed"])
    async def test_any_other_run_is_refused(self, author, status):
        run = await self._run(author, status)

        with patch(ENQUEUE) as enqueue, pytest.raises(ValueError, match="only a failed"):
            await WorkflowService.resume(str(run.id), user=author)
        enqueue.assert_not_called()

    async def test_an_unknown_run_reads_as_absent(self, author):
        from django_ai_sdk.workflows.models import WorkflowRun

        with pytest.raises(WorkflowRun.DoesNotExist):
            await WorkflowService.resume(str(uuid4()), user=author)


@pytest.mark.django_db(transaction=True)
@pytest.mark.asyncio
class TestWorkflowServiceInputsSchema:
    async def test_it_returns_the_declared_shape(self, author):
        definition = WorkflowDefinition(
            name="test-workflow",
            input_fields={"document": FieldDefinition(type="str")},
            steps=[StepDefinition(name="result", agent_id="asst-1")],
        )
        record = await WorkflowService.create("WF", definition, user=author)

        schema = await WorkflowService.get_inputs_schema(str(record.id), user=author)

        assert schema["properties"]["document"] == {"title": "Document", "type": "string"}
        assert schema["required"] == ["document"]

    async def test_a_definition_declaring_nothing_is_open(self, author):
        record = await WorkflowService.create("WF", make_definition(), user=author)

        assert await WorkflowService.get_inputs_schema(str(record.id), user=author) == {
            "type": "object",
            "additionalProperties": True,
        }

    async def test_an_unknown_id_reads_as_absent(self, author):
        assert await WorkflowService.get_inputs_schema(str(uuid4()), user=author) is None

    async def test_an_inactive_row_reads_as_absent(self, author):
        record = await WorkflowService.create("WF", make_definition(), user=author)
        await WorkflowService.update(str(record.id), user=author, active=False)

        assert await WorkflowService.get_inputs_schema(str(record.id), user=author) is None


@pytest.mark.django_db(transaction=True)
@pytest.mark.asyncio
class TestWorkflowServiceListListeners:
    async def test_returns_registered_listeners(self, author):
        class MyListener:
            description = "does something"

        with patch(
            "django_ai_sdk.workflows.services.get_listener_registry",
            return_value={"my_listener": MyListener},
        ):
            listeners = await WorkflowService.list_listeners(user=author)

        assert listeners == [{"key": "my_listener", "description": "does something"}]

    async def test_empty_when_no_listeners_registered(self, author):
        with patch(
            "django_ai_sdk.workflows.services.get_listener_registry",
            return_value={},
        ):
            assert await WorkflowService.list_listeners(user=author) == []

    async def test_it_takes_the_manage_permission(self):
        from tests.factories.db import UserFactory

        with pytest.raises(PermissionDenied):
            await WorkflowService.list_listeners(user=await UserFactory.acreate())


def draft_definition():
    return WorkflowDefinition(
        name="draft",
        title="Reply to a customer",
        steps=[
            StepDefinition(name="draft", title="Draft the reply"),
            StepDefinition(type="approval", name="gate", requires=["draft"]),
        ],
    )


def finished_definition():
    return WorkflowDefinition(
        name="draft",
        title="Reply to a customer",
        steps=[
            StepDefinition(name="draft", title="Draft the reply", agent_id="asst-1"),
            StepDefinition(
                type="approval", name="gate", requires=["draft"], config={"prompt": "Send it?"}
            ),
        ],
    )


@pytest.mark.django_db(transaction=True)
@pytest.mark.asyncio
class TestWorkflowServiceDrafts:
    async def test_an_unfinished_workflow_is_saved_switched_off(self, author):
        from django_ai_sdk.workflows.registry import get_stored_workflow_issues

        record = await WorkflowService.create("Draft", draft_definition(), user=author)

        assert record.active is False
        assert [i.code for i in get_stored_workflow_issues(record)] == ["needs_agent", "needs_question"]

    async def test_an_unfinished_workflow_is_not_created_switched_on(self, author):
        from django_ai_sdk.workflows.models import Workflow
        from django_ai_sdk.workflows.services import WorkflowNotReady

        with pytest.raises(WorkflowNotReady, match="needs an agent"):
            await WorkflowService.create("Draft", draft_definition(), user=author, active=True)
        assert not await Workflow.objects.filter(name="Draft").aexists()

    async def test_a_finished_workflow_can_be_created_switched_off(self, author):
        record = await WorkflowService.create(
            "Later", finished_definition(), user=author, active=False
        )

        assert record.active is False

    async def test_a_draft_does_not_switch_on(self, author):
        from django_ai_sdk.workflows.services import WorkflowNotReady

        record = await WorkflowService.create("Draft", draft_definition(), user=author)

        with pytest.raises(WorkflowNotReady, match="cannot be switched on"):
            await WorkflowService.update(str(record.id), user=author, active=True)
        with pytest.raises(WorkflowNotReady, match="cannot be switched on"):
            await WorkflowService.update(
                str(record.id), user=author, workflow=draft_definition(), active=True
            )
        await record.arefresh_from_db()
        assert record.active is False

    async def test_a_finished_draft_switches_on(self, author):
        record = await WorkflowService.create("Draft", draft_definition(), user=author)

        updated = await WorkflowService.update(
            str(record.id), user=author, workflow=finished_definition(), active=True
        )

        assert updated.active is True

    async def test_an_unfinished_change_to_a_workflow_that_is_on_is_refused(self, author):
        from django_ai_sdk.workflows.services import WorkflowNotReady

        record = await WorkflowService.create("Live", finished_definition(), user=author)

        with pytest.raises(WorkflowNotReady, match="is on"):
            await WorkflowService.update(str(record.id), user=author, workflow=draft_definition())
        switched_off = await WorkflowService.update(
            str(record.id), user=author, workflow=draft_definition(), active=False
        )
        assert switched_off.active is False
        assert switched_off.definition["steps"][0]["agent_id"] == ""

    async def test_a_draft_does_not_start(self, author):
        from django_ai_sdk.workflows.services import WorkflowNotReady

        record = await WorkflowService.create("Draft", draft_definition(), user=author)

        with patch(ENQUEUE) as enqueue, pytest.raises(WorkflowNotReady, match="cannot run"):
            await WorkflowService.start(record.slug, user=author)
        enqueue.assert_not_called()

    async def test_a_workflow_that_is_on_but_unfinished_does_not_start(self, author):
        from django_ai_sdk.workflows.models import Workflow
        from django_ai_sdk.workflows.services import WorkflowNotReady

        record = await WorkflowService.create("Live", finished_definition(), user=author)
        await Workflow.objects.filter(pk=record.pk).aupdate(
            definition=draft_definition().model_dump()
        )

        with patch(ENQUEUE) as enqueue, pytest.raises(WorkflowNotReady, match="needs an agent"):
            await WorkflowService.start(record.slug, user=author)
        enqueue.assert_not_called()

    async def test_a_draft_is_not_runnable_and_its_triggers_never_fire(self, author):
        from asgiref.sync import sync_to_async
        from django_ai_sdk.workflows.models import Workflow
        from django_ai_sdk.workflows.triggers import declared_workflows

        definition = WorkflowDefinition.model_validate(
            {
                **draft_definition().model_dump(),
                "triggers": [{"kind": "event", "name": "on-mail", "event": "mail"}],
            }
        )
        record = await WorkflowService.create("Draft", definition, user=author)
        await Workflow.objects.filter(pk=record.pk).aupdate(active=True)

        assert record.slug not in await WorkflowService.list_runnable(user=author)
        assert record.slug not in [key for key, *_ in await sync_to_async(declared_workflows)()]

    async def test_a_draft_still_refuses_real_breakage(self, author):
        from django_ai_sdk.errors import UserError

        broken = WorkflowDefinition(
            steps=[StepDefinition(name="a"), StepDefinition(name="b", requires=["missing"])]
        )

        with pytest.raises(UserError):
            await WorkflowService.create("Broken", broken, user=author)

    async def test_a_title_change_does_not_stop_a_resume(self, author):
        from django_ai_sdk.workflows.models import WorkflowRun

        record = await WorkflowService.create("WF", finished_definition(), user=author)
        with patch(ENQUEUE):
            run = await WorkflowService.start(record.slug, user=author)
        await WorkflowRun.objects.filter(pk=run.pk).aupdate(status=WorkflowRun.Status.FAILED)
        retitled = finished_definition().model_copy(update={"title": "New title"})
        await WorkflowService.update(str(record.id), user=author, workflow=retitled)

        with patch(ENQUEUE):
            resumed = await WorkflowService.resume(str(run.pk), user=author)

        assert resumed.status == "pending"


APPROVE = "django_ai_sdk_workflows.approve_steprun"


async def waiting_run(author, starter, *, title="Reply to a customer"):
    from django.utils import timezone
    from django_ai_sdk.workflows.models import StepRun, WorkflowRun

    record = await WorkflowService.create("Reply", finished_definition(), user=author)
    definition = {**record.definition, "title": title}
    run = await WorkflowRun.objects.acreate(
        workflow=record,
        workflow_key=record.slug,
        workflow_definition=definition,
        inputs={"topic": "refund"},
        user=author,
        started_by=starter,
        status=WorkflowRun.Status.RUNNING,
        task_id="task-1",
        started_at=timezone.now(),
    )
    await StepRun.objects.acreate(
        run=run, sequence=0, step_name="draft", status="completed", output="Dear customer"
    )
    await StepRun.objects.acreate(
        run=run,
        sequence=1,
        step_name="gate",
        status="waiting",
        detail="Send it?",
        started_at=timezone.now(),
    )
    return run


def count_approval_queries(user) -> int:
    from asgiref.sync import async_to_sync
    from django.db import connection
    from django.test.utils import CaptureQueriesContext

    with CaptureQueriesContext(connection) as captured:
        async_to_sync(WorkflowService.list_approvals)(user=user)
    return len(captured.captured_queries)


@pytest.mark.django_db(transaction=True)
@pytest.mark.asyncio
class TestWorkflowServiceApprovals:
    async def test_an_approver_sees_what_waits_for_them(self, author):
        from tests.factories.db import VIEW_WORKFLOW_RUNS, UserFactory, agrant

        approver = await agrant(await UserFactory.acreate(), APPROVE, VIEW_WORKFLOW_RUNS)
        run = await waiting_run(author, author)

        (item,) = await WorkflowService.list_approvals(user=approver)

        assert item["run_id"] == str(run.pk)
        assert item["workflow_title"] == "Reply to a customer"
        assert (item["step"], item["step_title"], item["question"]) == ("gate", "", "Send it?")
        assert item["inputs"] == {"topic": "refund"}
        assert item["earlier_steps"] == [
            {"step": "draft", "title": "Draft the reply", "output": "Dear customer"}
        ]
        assert item["started_by"] == author.get_username()
        assert item["deadline"] > item["waiting_since"]

    async def test_the_starter_does_not_see_their_own_run(self, author):
        from tests.factories.db import VIEW_WORKFLOW_RUNS, agrant

        await agrant(author, APPROVE, VIEW_WORKFLOW_RUNS)
        await waiting_run(author, author)

        assert await WorkflowService.list_approvals(user=author) == []

    async def test_someone_who_may_not_approve_sees_nothing(self, author):
        from tests.factories.db import VIEW_WORKFLOW_RUNS, UserFactory, agrant

        viewer = await agrant(await UserFactory.acreate(), VIEW_WORKFLOW_RUNS)
        await waiting_run(author, author)

        assert await WorkflowService.list_approvals(user=viewer) == []

    async def test_a_decided_or_stopped_step_is_not_listed(self, author):
        from django_ai_sdk.workflows.models import StepRun, WorkflowRun
        from tests.factories.db import VIEW_WORKFLOW_RUNS, UserFactory, agrant

        approver = await agrant(await UserFactory.acreate(), APPROVE, VIEW_WORKFLOW_RUNS)
        decided = await waiting_run(author, author)
        await StepRun.objects.filter(run=decided, step_name="gate").aupdate(status="running")
        cancelled = await waiting_run(author, author)
        await WorkflowRun.objects.filter(pk=cancelled.pk).aupdate(status="cancelled")

        assert await WorkflowService.list_approvals(user=approver) == []

    async def test_more_waiting_runs_cost_no_more_queries(self, author):
        from asgiref.sync import sync_to_async
        from tests.factories.db import VIEW_WORKFLOW_RUNS, UserFactory, agrant

        approver = await agrant(await UserFactory.acreate(), APPROVE, VIEW_WORKFLOW_RUNS)
        await waiting_run(author, author)
        await WorkflowService.list_approvals(user=approver)
        few = await sync_to_async(count_approval_queries)(approver)

        for _ in range(3):
            await waiting_run(author, author)

        assert len(await WorkflowService.list_approvals(user=approver)) == 4
        assert await sync_to_async(count_approval_queries)(approver) == few
