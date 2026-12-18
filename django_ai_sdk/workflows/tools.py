from __future__ import annotations

import json
from functools import partial
from typing import TYPE_CHECKING, Any

from django.core.exceptions import ValidationError
from haystack.tools import Tool

from django_ai_sdk.errors import UserError
from django_ai_sdk.permissions import PermissionDenied
from django_ai_sdk.utils import is_signed_in
from django_ai_sdk.workflows.models import StepRun, Workflow, WorkflowRun
from django_ai_sdk.workflows.runs import validate_inputs
from django_ai_sdk.workflows.services import WorkflowService
from django_ai_sdk.workflows.steps import is_in_workflow_run

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from django.contrib.auth.base_user import AbstractBaseUser
    from django.contrib.auth.models import AnonymousUser

    from django_ai_sdk.workflows.schemas import WorkflowDefinition

    User = AbstractBaseUser | AnonymousUser | None
    OnStarted = Callable[[WorkflowRun, str], Awaitable[None]]

RUN_SUMMARY_LIMIT = 3000
FINISHED_STATUSES = frozenset(
    {WorkflowRun.Status.COMPLETED, WorkflowRun.Status.FAILED, WorkflowRun.Status.CANCELLED}
)

NOT_ALLOWED = "You may not run workflows."
NOT_ALLOWED_TO_DECIDE = "You may not decide this step."
NO_RUN = "No run with that id."
INPUTS_NOT_PAIRS = "inputs must be a list of {name, value} pairs."
IN_A_RUN = "Not available inside a workflow run."
NOTHING_WAITING = "That run is not waiting for a decision."


def no_such_workflow(workflow: str) -> str:
    return f"There is no workflow {workflow!r} you can start. Call find_workflows first."


def describe_inputs(definition: WorkflowDefinition) -> str:
    fields = [
        f"{name}{'' if field.required else ' (optional)'}"
        + (f": {field.description}" if field.description else "")
        for name, field in sorted(
            definition.input_fields.items(), key=lambda item: (not item[1].required, item[0])
        )
    ]
    return "; ".join(fields) or "no inputs"


def format_output(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        return "\n".join(f"- {key}: {item}" for key, item in value.items())
    return json.dumps(value, default=str, indent=2)


async def summarize_run(run: WorkflowRun) -> str:
    """A finished run in a few lines: its last output, why it failed, or that it stopped."""
    if run.status == WorkflowRun.Status.CANCELLED:
        return f"{run.workflow_key} was cancelled."
    if run.status == WorkflowRun.Status.FAILED:
        failed = (
            await StepRun.objects.filter(run=run, status=StepRun.Status.FAILED)
            .order_by("-sequence")
            .afirst()
        )
        reason = run.error or (failed.detail if failed else "") or "no reason given"
        return f"{run.workflow_key} failed: {reason}"
    outputs = run.outputs or {}
    # jsonb does not keep key order: the last step is the one that ran last.
    approvals = {
        step.get("name")
        for step in (run.workflow_definition or {}).get("steps", [])
        if step.get("type") == "approval"
    }
    ran = [
        name
        async for name in StepRun.objects.filter(run=run, status=StepRun.Status.COMPLETED)
        .order_by("-sequence")
        .values_list("step_name", flat=True)
        if name in outputs
    ]
    last = (
        next((name for name in ran if name not in approvals), None)
        or next(iter(ran), None)
        or next(reversed(outputs), None)
    )
    if last is None:
        return f"{run.workflow_key} finished."
    return format_output(outputs[last])[:RUN_SUMMARY_LIMIT]


def parse_workflow_inputs(inputs: Any) -> dict[str, Any] | None:
    if inputs is None or isinstance(inputs, dict):
        return inputs or {}
    if isinstance(inputs, list) and all(
        isinstance(pair, dict) and isinstance(pair.get("name"), str) for pair in inputs
    ):
        return {pair["name"]: pair.get("value") for pair in inputs}
    return None


async def check_workflow_start(workflow: str, inputs: Any, *, user: User) -> str | None:
    """Why `start_workflow` would refuse this start (unknown, not allowed, bad inputs), or None."""
    inputs = parse_workflow_inputs(inputs)
    if inputs is None:
        return INPUTS_NOT_PAIRS
    try:
        runnable = await WorkflowService.list_runnable(user=user)
    except PermissionDenied:
        return NOT_ALLOWED
    definition = runnable.get(workflow)
    if definition is None:
        return no_such_workflow(workflow)
    try:
        validate_inputs(definition, inputs)
    except UserError as exc:
        return f"Not started: {exc}"
    return None


def run_id_parameters(description: str) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {"run_id": {"type": "string", "description": description}},
        "required": ["run_id"],
    }


async def find_workflows(*, user: User) -> str:
    try:
        runnable = await WorkflowService.list_runnable(user=user)
    except PermissionDenied:
        return NOT_ALLOWED
    lines = [
        f"- {key}: inputs {describe_inputs(definition)}"
        for key, definition in sorted(runnable.items())
    ]
    return "\n".join(lines) or "No workflows are available."


async def start_workflow(
    workflow: str,
    inputs: Any = None,
    *,
    user: User,
    thread_id: str,
    on_started: OnStarted | None,
) -> str:
    if is_in_workflow_run():
        return IN_A_RUN
    if refusal := await check_workflow_start(workflow, inputs, user=user):
        return refusal
    try:
        run = await WorkflowService.start(workflow, inputs=parse_workflow_inputs(inputs), user=user)
    except Workflow.DoesNotExist:
        return no_such_workflow(workflow)
    except PermissionDenied:
        return NOT_ALLOWED
    except UserError as exc:
        return f"Not started: {exc}"
    if on_started is not None:
        await on_started(run, thread_id)
    name = (run.workflow_definition or {}).get("title") or workflow
    return json.dumps(
        {
            "run_id": str(run.id),
            "workflow_id": str(run.workflow_id) if run.workflow_id else None,
            "workflow": workflow,
            "name": name,
            "message": f"Started {workflow}. Call check_workflow_run with run_id for its status.",
        }
    )


async def check_workflow_run(run_id: str, *, user: User) -> str:
    try:
        run = await WorkflowService.get_run(run_id, user=user)
    except (ValidationError, ValueError):
        run = None
    if run is None:
        return NO_RUN
    waiting = await StepRun.objects.filter(run=run, status=StepRun.Status.WAITING).afirst()
    if waiting is not None:
        detail = f": {waiting.detail}" if waiting.detail else ""
        return f"{run.workflow_key} is waiting for a decision on {waiting.step_name}{detail}."
    if run.status in FINISHED_STATUSES:
        return await summarize_run(run)
    return f"{run.workflow_key} is {run.status}."


async def stop_workflow_run(run_id: str, *, user: User) -> str:
    try:
        run = await WorkflowService.cancel(run_id, user=user)
    except PermissionDenied:
        return NOT_ALLOWED
    except UserError as exc:
        return f"Not stopped: {exc}"
    except (WorkflowRun.DoesNotExist, ValidationError, ValueError):
        return NO_RUN
    return f"Stopped {run.workflow_key} (run {run.id}). The step in flight finishes first."


async def resume_workflow_run(run_id: str, *, user: User) -> str:
    if is_in_workflow_run():
        return IN_A_RUN
    try:
        run = await WorkflowService.resume(run_id, user=user)
    except PermissionDenied:
        return NOT_ALLOWED
    except UserError as exc:
        return f"Not resumed: {exc}"
    except (WorkflowRun.DoesNotExist, ValidationError, ValueError):
        return NO_RUN
    return (
        f"Resumed {run.workflow_key} (run {run.id}); it continues after the steps that "
        "completed. Call check_workflow_run with that id for its status."
    )


async def decide_workflow_step(run_id: str, approved: bool, note: str = "", *, user: User) -> str:
    if is_in_workflow_run():
        return IN_A_RUN
    try:
        run = await WorkflowService.get_run(run_id, user=user)
    except (ValidationError, ValueError):
        run = None
    if run is None:
        return NO_RUN
    waiting = await StepRun.objects.filter(run=run, status=StepRun.Status.WAITING).afirst()
    if waiting is None:
        return NOTHING_WAITING
    try:
        await WorkflowService.decide(
            str(run.id), waiting.step_name, approved=approved, note=note, user=user
        )
    except PermissionDenied:
        return NOT_ALLOWED_TO_DECIDE
    except UserError as exc:
        return f"Not decided: {exc}"
    except WorkflowRun.DoesNotExist:
        return NO_RUN
    verdict = "Approved" if approved else "Rejected"
    return f"{verdict} {waiting.step_name} of {run.workflow_key} (run {run.id})."


def find_workflows_tool(*, thread_id: str = "", user: User = None, **kwargs: Any) -> list[Tool]:
    if not is_signed_in(user):
        return []
    return [
        Tool(
            name="find_workflows",
            description=(
                "List the workflows the user may start, each with its inputs. Call this before "
                "start_workflow, and ask the user for any required input you do not know."
            ),
            parameters={"type": "object", "properties": {}},
            async_function=partial(find_workflows, user=user),
        )
    ]


def start_workflow_tool(
    *,
    thread_id: str = "",
    user: User = None,
    on_started: OnStarted | None = None,
    **kwargs: Any,
) -> list[Tool]:
    if not is_signed_in(user):
        return []
    return [
        Tool(
            name="start_workflow",
            description=(
                "Start a workflow the user may run, with its inputs. Find the key and inputs with "
                "find_workflows first."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "workflow": {
                        "type": "string",
                        "description": "The workflow key, as find_workflows lists it.",
                    },
                    "inputs": {
                        "type": "array",
                        "description": "One entry per input find_workflows lists.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "name": {"type": "string"},
                                "value": {"type": "string"},
                            },
                            "required": ["name", "value"],
                            "additionalProperties": False,
                        },
                    },
                },
                "required": ["workflow", "inputs"],
                "additionalProperties": False,
            },
            async_function=partial(
                start_workflow, user=user, thread_id=thread_id, on_started=on_started
            ),
        )
    ]


def check_workflow_run_tool(*, thread_id: str = "", user: User = None, **kwargs: Any) -> list[Tool]:
    if not is_signed_in(user):
        return []
    return [
        Tool(
            name="check_workflow_run",
            description="Check a workflow run started earlier: its status, or its result.",
            parameters=run_id_parameters("The run id start_workflow gave."),
            async_function=partial(check_workflow_run, user=user),
        )
    ]


def stop_workflow_run_tool(*, thread_id: str = "", user: User = None, **kwargs: Any) -> list[Tool]:
    """Opt-in: not in `workflow_tools()`."""
    if not is_signed_in(user):
        return []
    return [
        Tool(
            name="stop_workflow_run",
            description="Stop a pending or running workflow run the user started.",
            parameters=run_id_parameters("The run to stop."),
            async_function=partial(stop_workflow_run, user=user),
        )
    ]


def resume_workflow_run_tool(
    *, thread_id: str = "", user: User = None, **kwargs: Any
) -> list[Tool]:
    """Opt-in: not in `workflow_tools()`."""
    if not is_signed_in(user):
        return []
    return [
        Tool(
            name="resume_workflow_run",
            description=(
                "Run a failed or cancelled workflow run again, continuing after the steps that "
                "completed."
            ),
            parameters=run_id_parameters("The run to resume."),
            async_function=partial(resume_workflow_run, user=user),
        )
    ]


def decide_workflow_step_tool(
    *, thread_id: str = "", user: User = None, **kwargs: Any
) -> list[Tool]:
    """Opt-in: not in `workflow_tools()`."""
    if not is_signed_in(user):
        return []
    return [
        Tool(
            name="decide_workflow_step",
            description=(
                "Approve or reject the step a workflow run is waiting on. Only for a run someone "
                "else started, and only when the user has said which way to decide."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "run_id": {"type": "string", "description": "The run waiting for a decision."},
                    "approved": {
                        "type": "boolean",
                        "description": "True to approve the step, false to reject it.",
                    },
                    "note": {"type": "string", "description": "Why, kept with the decision."},
                },
                "required": ["run_id", "approved"],
            },
            async_function=partial(decide_workflow_step, user=user),
        )
    ]


def workflow_tools(*, on_started: OnStarted | None = None) -> list[Callable[..., list[Tool]]]:
    """The default set for an agent's `tools`: find_workflows, start_workflow, check_workflow_run.

    `on_started(run, thread_id)` runs after each start, e.g. to remember where to post the result.
    """
    return [
        find_workflows_tool,
        partial(start_workflow_tool, on_started=on_started),
        check_workflow_run_tool,
    ]


__all__ = [
    "FINISHED_STATUSES",
    "RUN_SUMMARY_LIMIT",
    "check_workflow_run",
    "check_workflow_run_tool",
    "check_workflow_start",
    "decide_workflow_step",
    "decide_workflow_step_tool",
    "describe_inputs",
    "find_workflows",
    "find_workflows_tool",
    "format_output",
    "resume_workflow_run",
    "resume_workflow_run_tool",
    "start_workflow",
    "start_workflow_tool",
    "stop_workflow_run",
    "stop_workflow_run_tool",
    "summarize_run",
    "workflow_tools",
]
