from __future__ import annotations

from unittest.mock import AsyncMock, patch
from uuid import uuid4

import pytest
from django.test import override_settings

from django_ai_sdk.agents import Agent
from django_ai_sdk.errors import NotFound, UserError
from django_ai_sdk.permissions import AllowAll
from django_ai_sdk.testing import FakeLLM
from django_ai_sdk.workflows.listeners import RunListener
from django_ai_sdk.workflows.models import StepRun, Workflow, WorkflowRun
from django_ai_sdk.workflows.schemas import (
    FieldDefinition,
    ListenerDefinition,
    StepDefinition,
    WorkflowDefinition,
)
from django_ai_sdk.workflows.services import WorkflowService

from tests.mocks.workflow import AGENT_GET

HEARD: list[str] = []


class Loud(RunListener):
    description = "Records what it hears."

    async def on_step_start(self, ctx, step):
        HEARD.append(f"start:{step.name}")

    async def on_step_end(self, ctx, step, outcome):
        HEARD.append(f"end:{step.name}")


def agent_on(fake: FakeLLM) -> Agent:
    class Faked(Agent):
        _skip_auto_register = True
        permissions = [AllowAll]
        name = "faked"
        model = "fake"
        title_generation = False
        llm = fake

    return Faked()


def definition(*steps: StepDefinition, **kwargs) -> WorkflowDefinition:
    return WorkflowDefinition(name="wf", steps=list(steps), **kwargs)


@pytest.fixture
async def author():
    from tests.factories.db import MANAGE_WORKFLOWS, UserFactory, agrant

    return await agrant(await UserFactory.acreate(), MANAGE_WORKFLOWS)


@pytest.fixture
async def stored(author):
    return await WorkflowService.create(
        "Triage",
        definition(
            StepDefinition(name="draft", agent_id="a1", instruction="Write a draft."),
            StepDefinition(
                name="polish", agent_id="a2", requires=["draft"], instruction="Polish it."
            ),
        ),
        user=author,
    )


@pytest.mark.django_db(transaction=True)
@pytest.mark.asyncio
class TestTestStep:
    async def test_an_agent_step_answers_from_the_agent_without_recording_a_run(
        self, author, stored
    ):
        fake = FakeLLM("polished")
        with patch(AGENT_GET, AsyncMock(return_value=agent_on(fake))):
            result = await WorkflowService.test_step(
                str(stored.id), "polish", user=author, earlier={"draft": "rough draft"}
            )

        assert result["status"] == "completed"
        assert result["output"] == "polished"
        assert result["duration_ms"] >= 0
        assert "rough draft" in fake.calls[0][-1].text
        assert "Polish it." in fake.calls[0][-1].text
        assert await WorkflowRun.objects.acount() == 0
        assert await StepRun.objects.acount() == 0

    async def test_a_missing_earlier_output_skips_the_step(self, author, stored):
        fake = FakeLLM("never")
        with patch(AGENT_GET, AsyncMock(return_value=agent_on(fake))):
            result = await WorkflowService.test_step(str(stored.id), "polish", user=author)

        assert result["status"] == "skipped"
        assert result["detail"] == "draft was skipped"
        assert fake.calls == []

    async def test_an_unsaved_definition_is_tested_instead_of_the_stored_one(self, author, stored):
        fake = FakeLLM("fresh")
        edited = definition(StepDefinition(name="fresh", agent_id="a3"))
        with patch(AGENT_GET, AsyncMock(return_value=agent_on(fake))) as get:
            result = await WorkflowService.test_step(
                str(stored.id), "fresh", user=author, workflow=edited
            )

        assert result["status"] == "completed"
        get.assert_awaited_once_with("a3")

    async def test_an_agent_failure_is_a_failed_result(self, author, stored):
        with patch(AGENT_GET, AsyncMock(side_effect=NotFound("Agent 'a1' not found"))):
            result = await WorkflowService.test_step(str(stored.id), "draft", user=author)

        assert result["status"] == "failed"
        assert "not found" in result["detail"]

    async def test_an_approval_step_is_refused(self, author, stored):
        edited = definition(
            StepDefinition(name="ok", type="approval", config={"prompt": "Ship it?"})
        )
        with pytest.raises(UserError, match="Approval steps can't be tested on their own"):
            await WorkflowService.test_step(str(stored.id), "ok", user=author, workflow=edited)

    async def test_an_unknown_step_is_not_found(self, author, stored):
        with pytest.raises(NotFound):
            await WorkflowService.test_step(str(stored.id), "nope", user=author)

    async def test_a_draft_gap_elsewhere_is_allowed_but_not_in_the_tested_step(
        self, author, stored
    ):
        edited = definition(
            StepDefinition(name="ready", agent_id="a1"),
            StepDefinition(name="gap", agent_id=""),
        )
        with patch(AGENT_GET, AsyncMock(return_value=agent_on(FakeLLM("ok")))):
            result = await WorkflowService.test_step(
                str(stored.id), "ready", user=author, workflow=edited
            )
        assert result["status"] == "completed"

        with pytest.raises(UserError, match="needs an agent"):
            await WorkflowService.test_step(str(stored.id), "gap", user=author, workflow=edited)

    async def test_a_broken_definition_is_refused(self, author, stored):
        edited = definition(StepDefinition(name="late", agent_id="a1", requires=["missing"]))
        with pytest.raises(UserError, match="requires"):
            await WorkflowService.test_step(str(stored.id), "late", user=author, workflow=edited)

    async def test_declared_inputs_are_checked(self, author, stored):
        edited = definition(
            StepDefinition(name="reply", agent_id="a1"),
            input_fields={"topic": FieldDefinition(type="str", required=True)},
        )
        with pytest.raises(UserError, match="inputs"):
            await WorkflowService.test_step(str(stored.id), "reply", user=author, workflow=edited)

    @override_settings(
        AI_SDK_WORKFLOWS={"LISTENERS": {"loud": "tests.unit.test_workflow_step_test.Loud"}}
    )
    async def test_no_listener_hears_it(self, author, stored):
        HEARD.clear()
        loud = [ListenerDefinition(type="loud")]
        edited = definition(
            StepDefinition(name="draft", agent_id="a1", listeners=loud), listeners=loud
        )
        with patch(AGENT_GET, AsyncMock(return_value=agent_on(FakeLLM("ok")))):
            result = await WorkflowService.test_step(
                str(stored.id), "draft", user=author, workflow=edited
            )

        assert result["status"] == "completed"
        assert HEARD == []

    async def test_only_a_manager_of_the_workflow_may_test_it(self, stored):
        from tests.factories.db import UserFactory

        stranger = await UserFactory.acreate()
        with pytest.raises(Workflow.DoesNotExist):
            await WorkflowService.test_step(str(stored.id), "draft", user=stranger)

    async def test_an_unknown_workflow_is_not_found(self, author):
        with pytest.raises(Workflow.DoesNotExist):
            await WorkflowService.test_step(str(uuid4()), "draft", user=author)


@pytest.mark.django_db
@pytest.mark.parametrize("root", ["/api/workflows/", "/drf/workflows/"])
def test_the_endpoint_runs_one_step(client, root):
    from tests.factories.db import MANAGE_WORKFLOWS, UserFactory, grant

    user = grant(UserFactory.create(), MANAGE_WORKFLOWS)
    record = Workflow.objects.create(
        name="Http", definition={"name": "http", "steps": [{"name": "one", "agent_id": "a1"}]}
    )
    client.force_login(user)
    with patch(AGENT_GET, AsyncMock(return_value=agent_on(FakeLLM("hi")))):
        response = client.post(
            f"{root}{record.pk}/steps/one/test/",
            {"inputs": {}, "earlier": {}},
            content_type="application/json",
        )

    assert response.status_code == 200, response.content
    body = response.json()
    assert (body["status"], body["output"], body["detail"]) == ("completed", "hi", "")
    assert isinstance(body["duration_ms"], int)


@pytest.mark.django_db
@pytest.mark.parametrize("root", ["/api/workflows/", "/drf/workflows/"])
def test_the_endpoint_refuses_an_approval_step(client, root):
    from tests.factories.db import MANAGE_WORKFLOWS, UserFactory, grant

    user = grant(UserFactory.create(), MANAGE_WORKFLOWS)
    record = Workflow.objects.create(
        name="Http",
        definition={
            "name": "http",
            "steps": [{"name": "ok", "type": "approval", "config": {"prompt": "Go?"}}],
        },
    )
    client.force_login(user)
    response = client.post(f"{root}{record.pk}/steps/ok/test/", {}, content_type="application/json")

    assert response.status_code == 400
    assert "Approval steps can't be tested on their own" in response.json()["message"]
