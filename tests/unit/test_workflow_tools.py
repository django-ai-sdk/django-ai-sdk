import json
from unittest.mock import AsyncMock, patch

import pytest

from django_ai_sdk.permissions import PermissionDenied
from django_ai_sdk.utils import scoped
from django_ai_sdk.workflows.schemas import FieldDefinition, StepDefinition, WorkflowDefinition
from django_ai_sdk.workflows.services import WorkflowService
from django_ai_sdk.workflows.tools import (
    check_workflow_run_tool,
    check_workflow_start,
    find_workflows_tool,
    start_workflow_tool,
    workflow_tools,
)

from tests.mocks.workflow import ENQUEUE


@pytest.fixture
async def user():
    from tests.factories.db import MANAGE_WORKFLOWS, UserFactory, agrant

    return await agrant(await UserFactory.acreate(), MANAGE_WORKFLOWS)


def needs_topic() -> WorkflowDefinition:
    return WorkflowDefinition(
        name="needs-topic",
        input_fields={
            "topic": FieldDefinition(description="What to write about"),
            "tone": FieldDefinition(required=False),
        },
        steps=[StepDefinition(name="result", agent_id="asst-1")],
    )


async def a_stored_workflow(user) -> str:
    return (await WorkflowService.create("Brief", needs_topic(), user=user)).slug


async def call(factory, user, *, thread_id="t1", **arguments):
    [tool] = factory(thread_id=thread_id, user=user)
    return await tool.async_function(**arguments)


async def a_run(user, slug, **fields):
    from django_ai_sdk.workflows.models import WorkflowRun

    with patch(ENQUEUE):
        run = await WorkflowService.start(slug, inputs={"topic": "x"}, user=user)
    if fields:
        await WorkflowRun.objects.filter(pk=run.pk).aupdate(**fields)
    return run


def test_the_default_set_is_find_start_and_check(django_user_model):
    signed_in = django_user_model(email="a@example.com")

    names = [tool.name for factory in workflow_tools() for tool in factory(user=signed_in)]

    assert names == ["find_workflows", "start_workflow", "check_workflow_run"]


def test_start_workflow_takes_a_strict_schema(django_user_model):
    [tool] = start_workflow_tool(user=django_user_model(email="a@example.com"))

    assert tool.parameters["additionalProperties"] is False
    assert tool.parameters["required"] == ["workflow", "inputs"]
    assert tool.parameters["properties"]["inputs"]["items"]["additionalProperties"] is False


@pytest.mark.parametrize(
    "factory", [find_workflows_tool, start_workflow_tool, check_workflow_run_tool]
)
def test_an_anonymous_user_gets_no_tools(factory):
    from django.contrib.auth.models import AnonymousUser

    assert factory(user=AnonymousUser()) == []
    assert factory(user=None) == []


@pytest.mark.django_db(transaction=True)
@pytest.mark.asyncio
class TestFindWorkflows:
    async def test_lists_each_workflow_with_its_inputs(self, user):
        slug = await a_stored_workflow(user)

        text = await call(find_workflows_tool, user)

        assert text == f"- {slug}: inputs topic: What to write about; tone (optional)"

    async def test_says_so_when_there_are_none(self, user):
        assert await call(find_workflows_tool, user) == "No workflows are available."

    async def test_a_user_who_may_not_run_workflows_is_told_so(self, user):
        with patch.object(
            WorkflowService, "list_runnable", AsyncMock(side_effect=PermissionDenied)
        ):
            assert await call(find_workflows_tool, user) == "You may not run workflows."


@pytest.mark.django_db(transaction=True)
@pytest.mark.asyncio
class TestStartWorkflow:
    async def test_starts_and_tells_the_run_for_a_run_card(self, user):
        from django_ai_sdk.workflows.models import WorkflowRun

        slug = await a_stored_workflow(user)
        pairs = [{"name": "topic", "value": "tea"}]

        with patch(ENQUEUE) as enqueue:
            reply = json.loads(await call(start_workflow_tool, user, workflow=slug, inputs=pairs))

        [run_id] = enqueue.call_args.args
        run = await WorkflowRun.objects.aget(pk=run_id)
        assert reply["run_id"] == str(run_id)
        assert reply["workflow_id"] == str(run.workflow_id)
        assert reply["workflow"] == reply["name"] == slug
        assert run.inputs == {"topic": "tea", "tone": None}

    async def test_a_pair_value_takes_the_declared_type(self, user):
        from django_ai_sdk.workflows.models import WorkflowRun

        definition = WorkflowDefinition(
            title="Counted",
            input_fields={
                "count": FieldDefinition(type="int"),
                "loud": FieldDefinition(type="bool"),
            },
            steps=[StepDefinition(name="result", agent_id="asst-1")],
        )
        slug = (await WorkflowService.create("Count", definition, user=user)).slug
        pairs = [{"name": "count", "value": "3"}, {"name": "loud", "value": "true"}]

        with patch(ENQUEUE) as enqueue:
            reply = json.loads(await call(start_workflow_tool, user, workflow=slug, inputs=pairs))

        [run_id] = enqueue.call_args.args
        assert (await WorkflowRun.objects.aget(pk=run_id)).inputs == {"count": 3, "loud": True}
        assert reply["name"] == "Counted"

    async def test_on_started_gets_the_run_and_the_thread(self, user):
        slug = await a_stored_workflow(user)
        on_started = AsyncMock()
        [find, start, check] = workflow_tools(on_started=on_started)

        with patch(ENQUEUE):
            await call(start, user, thread_id="thread-9", workflow=slug, inputs={"topic": "tea"})

        run, thread_id = on_started.call_args.args
        assert run.workflow_key == slug and thread_id == "thread-9"

    async def test_an_unknown_workflow_is_refused_without_naming_others(self, user):
        with patch(ENQUEUE) as enqueue:
            text = await call(start_workflow_tool, user, workflow="nope", inputs={})

        assert text == "There is no workflow 'nope' you can start. Call find_workflows first."
        enqueue.assert_not_called()

    async def test_missing_inputs_are_refused_before_anything_starts(self, user):
        slug = await a_stored_workflow(user)

        with patch(ENQUEUE) as enqueue:
            text = await call(start_workflow_tool, user, workflow=slug, inputs={})

        assert text.startswith("Not started:") and "topic" in text
        enqueue.assert_not_called()

    async def test_inputs_that_are_not_pairs_are_refused(self, user):
        slug = await a_stored_workflow(user)

        text = await call(start_workflow_tool, user, workflow=slug, inputs=["tea"])

        assert text == "inputs must be a list of {name, value} pairs."


@pytest.mark.django_db(transaction=True)
@pytest.mark.asyncio
class TestCheckWorkflowStart:
    async def test_a_valid_start_has_no_refusal(self, user):
        slug = await a_stored_workflow(user)

        assert await check_workflow_start(slug, {"topic": "tea"}, user=user) is None
        assert (
            await check_workflow_start(slug, [{"name": "topic", "value": "t"}], user=user) is None
        )

    async def test_a_user_who_may_not_run_workflows_is_refused(self, user):
        with patch.object(
            WorkflowService, "list_runnable", AsyncMock(side_effect=PermissionDenied)
        ):
            refusal = await check_workflow_start("x", {}, user=user)

        assert refusal == "You may not run workflows."


@pytest.mark.django_db(transaction=True)
@pytest.mark.asyncio
class TestCheckWorkflowRun:
    async def test_a_running_run_tells_its_status(self, user):
        run = await a_run(user, await a_stored_workflow(user), status="running")

        assert await call(check_workflow_run_tool, user, run_id=str(run.id)) == (
            f"{run.workflow_key} is running."
        )

    async def test_a_waiting_run_names_the_step_and_its_question(self, user):
        from django_ai_sdk.workflows.models import StepRun

        run = await a_run(user, await a_stored_workflow(user), status="running")
        await StepRun.objects.acreate(
            run=run, sequence=1, step_name="approve", status="waiting", detail="Refund 40 EUR?"
        )

        text = await call(check_workflow_run_tool, user, run_id=str(run.id))

        assert text == f"{run.workflow_key} is waiting for a decision on approve: Refund 40 EUR?."

    async def test_a_finished_run_gives_its_last_output(self, user):
        run = await a_run(
            user, await a_stored_workflow(user), status="completed", outputs={"result": "Done."}
        )

        assert await call(check_workflow_run_tool, user, run_id=str(run.id)) == "Done."

    async def test_a_finished_run_gives_its_last_steps_output_not_its_last_key(self, user):
        from django_ai_sdk.workflows.models import StepRun

        # jsonb keeps keys shortest first, so the stored order is not the order they ran in.
        names = ["draft", "a longer step name", "final", "approve"]
        run = await a_run(
            user,
            await a_stored_workflow(user),
            status="completed",
            outputs={
                "draft": "Draft.",
                "a longer step name": "Notes.",
                "final": "Done.",
                "approve": {"approved": True},
            },
            workflow_definition={
                "steps": [{"name": name} for name in names[:3]]
                + [{"name": "approve", "type": "approval"}]
            },
        )
        for sequence, name in enumerate(names, 1):
            await StepRun.objects.acreate(
                run=run, sequence=sequence, step_name=name, status="completed"
            )

        assert await call(check_workflow_run_tool, user, run_id=str(run.id)) == "Done."

    async def test_a_failed_run_says_why(self, user):
        run = await a_run(
            user, await a_stored_workflow(user), status="failed", error="provider 503"
        )

        assert await call(check_workflow_run_tool, user, run_id=str(run.id)) == (
            f"{run.workflow_key} failed: provider 503"
        )

    @pytest.mark.parametrize("run_id", ["not-a-uuid", "00000000-0000-4000-8000-000000000000"])
    async def test_an_unknown_or_malformed_id_is_no_run(self, user, run_id):
        assert await call(check_workflow_run_tool, user, run_id=run_id) == "No run with that id."

    async def test_someone_elses_run_is_no_run(self, user):
        from tests.factories.db import UserFactory

        run = await a_run(user, await a_stored_workflow(user))
        other = await UserFactory.acreate()

        assert await call(check_workflow_run_tool, other, run_id=str(run.id)) == (
            "No run with that id."
        )


@pytest.mark.django_db(transaction=True)
@pytest.mark.asyncio
class TestInsideAWorkflowRun:
    async def test_the_runner_marks_every_step_it_runs(self):
        from django_ai_sdk.workflows.runner import run_steps
        from django_ai_sdk.workflows.steps import is_in_workflow_run

        from tests.mocks.workflow import FakeStep

        seen = []

        class Probe(FakeStep):
            async def run(self, ctx):
                seen.append(is_in_workflow_run())
                return await super().run(ctx)

        await run_steps([Probe("a")])

        assert seen == [True]
        assert not is_in_workflow_run()

    async def test_start_workflow_refuses_inside_a_run(self, user):
        from django_ai_sdk.workflows.steps import workflow_step_running

        slug = await a_stored_workflow(user)

        with patch(ENQUEUE) as enqueue, scoped(workflow_step_running, True):
            text = await call(start_workflow_tool, user, workflow=slug, inputs={"topic": "tea"})

        assert text == "Not available inside a workflow run."
        enqueue.assert_not_called()

    async def test_find_and_check_still_work_inside_a_run(self, user):
        from django_ai_sdk.workflows.steps import workflow_step_running

        slug = await a_stored_workflow(user)

        with scoped(workflow_step_running, True):
            assert slug in await call(find_workflows_tool, user)


def test_stop_and_resume_are_not_in_the_default_set(django_user_model):
    from django_ai_sdk.workflows.tools import resume_workflow_run_tool, stop_workflow_run_tool

    signed_in = django_user_model(email="a@example.com")
    defaults = [tool.name for factory in workflow_tools() for tool in factory(user=signed_in)]

    assert stop_workflow_run_tool(user=signed_in)[0].name == "stop_workflow_run"
    assert resume_workflow_run_tool(user=signed_in)[0].name == "resume_workflow_run"
    assert not {"stop_workflow_run", "resume_workflow_run"} & set(defaults)


@pytest.mark.django_db(transaction=True)
@pytest.mark.asyncio
class TestStopAndResume:
    async def test_a_running_run_stops(self, user):
        from django_ai_sdk.workflows.tools import stop_workflow_run_tool

        run = await a_run(user, await a_stored_workflow(user), status="running")

        text = await call(stop_workflow_run_tool, user, run_id=str(run.id))

        assert text.startswith(f"Stopped {run.workflow_key} (run {run.id}).")

    async def test_a_finished_run_does_not_stop(self, user):
        from django_ai_sdk.workflows.tools import stop_workflow_run_tool

        run = await a_run(user, await a_stored_workflow(user), status="completed")

        text = await call(stop_workflow_run_tool, user, run_id=str(run.id))

        assert text.startswith("Not stopped:")

    @pytest.mark.parametrize("run_id", ["not-a-uuid", "00000000-0000-4000-8000-000000000000"])
    async def test_an_unknown_run_is_no_run(self, user, run_id):
        from django_ai_sdk.workflows.tools import resume_workflow_run_tool, stop_workflow_run_tool

        assert await call(stop_workflow_run_tool, user, run_id=run_id) == "No run with that id."
        assert await call(resume_workflow_run_tool, user, run_id=run_id) == "No run with that id."

    async def test_someone_elses_run_is_no_run(self, user):
        from django_ai_sdk.workflows.tools import stop_workflow_run_tool

        from tests.factories.db import UserFactory

        run = await a_run(user, await a_stored_workflow(user), status="running")
        other = await UserFactory.acreate()

        assert await call(stop_workflow_run_tool, other, run_id=str(run.id)) == (
            "No run with that id."
        )

    async def test_a_failed_run_resumes(self, user):
        from django_ai_sdk.workflows.tools import resume_workflow_run_tool

        run = await a_run(user, await a_stored_workflow(user), status="failed")

        with patch(ENQUEUE) as enqueue:
            text = await call(resume_workflow_run_tool, user, run_id=str(run.id))

        assert text.startswith(f"Resumed {run.workflow_key} (run {run.id});")
        enqueue.assert_called_once()

    async def test_a_completed_run_does_not_resume(self, user):
        from django_ai_sdk.workflows.tools import resume_workflow_run_tool

        run = await a_run(user, await a_stored_workflow(user), status="completed")

        with patch(ENQUEUE) as enqueue:
            text = await call(resume_workflow_run_tool, user, run_id=str(run.id))

        assert text.startswith("Not resumed:")
        enqueue.assert_not_called()

    async def test_resume_refuses_inside_a_run(self, user):
        from django_ai_sdk.workflows.steps import workflow_step_running
        from django_ai_sdk.workflows.tools import resume_workflow_run_tool

        run = await a_run(user, await a_stored_workflow(user), status="failed")

        with patch(ENQUEUE) as enqueue, scoped(workflow_step_running, True):
            text = await call(resume_workflow_run_tool, user, run_id=str(run.id))

        assert text == "Not available inside a workflow run."
        enqueue.assert_not_called()


def test_decide_is_not_in_the_default_set(django_user_model):
    from django_ai_sdk.workflows.tools import decide_workflow_step_tool

    signed_in = django_user_model(email="a@example.com")
    defaults = [tool.name for factory in workflow_tools() for tool in factory(user=signed_in)]

    assert decide_workflow_step_tool(user=signed_in)[0].name == "decide_workflow_step"
    assert "decide_workflow_step" not in defaults


SEND = "django_ai_sdk.workflows.services.runtime.send"


@pytest.fixture
async def approver():
    from tests.factories.db import VIEW_WORKFLOW_RUNS, UserFactory, agrant

    return await agrant(
        await UserFactory.acreate(), "django_ai_sdk_workflows.approve_steprun", VIEW_WORKFLOW_RUNS
    )


async def a_waiting_run(user):
    from django_ai_sdk.workflows.models import StepRun

    run = await a_run(user, await a_stored_workflow(user), status="running", task_id="task-1")
    await StepRun.objects.acreate(
        run=run, sequence=1, step_name="gate", status=StepRun.Status.WAITING
    )
    return run


@pytest.mark.django_db(transaction=True)
@pytest.mark.asyncio
class TestDecideWorkflowStep:
    @pytest.mark.parametrize(("approved", "verdict"), [(True, "Approved"), (False, "Rejected")])
    async def test_the_waiting_step_is_decided(self, user, approver, approved, verdict):
        from django_ai_sdk.workflows.tools import decide_workflow_step_tool

        run = await a_waiting_run(user)

        with patch(SEND, AsyncMock()) as send:
            text = await call(
                decide_workflow_step_tool,
                approver,
                run_id=str(run.id),
                approved=approved,
                note="ok",
            )

        assert text == f"{verdict} gate of {run.workflow_key} (run {run.id})."
        assert send.await_args.args[1]["approved"] is approved
        assert send.await_args.args[1]["note"] == "ok"

    async def test_a_run_with_nothing_waiting_is_refused(self, user, approver):
        from django_ai_sdk.workflows.tools import decide_workflow_step_tool

        run = await a_run(user, await a_stored_workflow(user), status="running", task_id="t")

        with patch(SEND, AsyncMock()) as send:
            text = await call(
                decide_workflow_step_tool, approver, run_id=str(run.id), approved=True
            )

        assert text == "That run is not waiting for a decision."
        send.assert_not_awaited()

    async def test_nobody_decides_their_own_run(self, user):
        from django_ai_sdk.workflows.models import StepRun
        from django_ai_sdk.workflows.tools import decide_workflow_step_tool

        from tests.factories.db import agrant

        owner = await agrant(user, "django_ai_sdk_workflows.approve_steprun")
        run = await a_waiting_run(owner)

        with patch(SEND, AsyncMock()) as send:
            text = await call(decide_workflow_step_tool, owner, run_id=str(run.id), approved=True)

        assert text == "You may not decide this step."
        send.assert_not_awaited()
        assert (await StepRun.objects.aget(run=run)).status == StepRun.Status.WAITING

    async def test_a_run_not_queued_yet_is_not_decided(self, user, approver):
        from django_ai_sdk.workflows.models import WorkflowRun
        from django_ai_sdk.workflows.tools import decide_workflow_step_tool

        run = await a_waiting_run(user)
        await WorkflowRun.objects.filter(pk=run.pk).aupdate(task_id="")

        text = await call(decide_workflow_step_tool, approver, run_id=str(run.id), approved=True)

        assert text.startswith("Not decided:")

    @pytest.mark.parametrize("run_id", ["not-a-uuid", "00000000-0000-4000-8000-000000000000"])
    async def test_an_unknown_run_is_no_run(self, approver, run_id):
        from django_ai_sdk.workflows.tools import decide_workflow_step_tool

        text = await call(decide_workflow_step_tool, approver, run_id=run_id, approved=True)

        assert text == "No run with that id."

    async def test_refuses_inside_a_run(self, user, approver):
        from django_ai_sdk.workflows.steps import workflow_step_running
        from django_ai_sdk.workflows.tools import decide_workflow_step_tool

        run = await a_waiting_run(user)

        with patch(SEND, AsyncMock()) as send, scoped(workflow_step_running, True):
            text = await call(
                decide_workflow_step_tool, approver, run_id=str(run.id), approved=True
            )

        assert text == "Not available inside a workflow run."
        send.assert_not_awaited()
