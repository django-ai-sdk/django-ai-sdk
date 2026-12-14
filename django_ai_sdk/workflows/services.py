from __future__ import annotations

import contextlib
import time
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any
from zoneinfo import ZoneInfo

from asgiref.sync import async_to_sync, sync_to_async
from django.core.exceptions import ImproperlyConfigured
from django.db.models.functions import Now
from django.utils import timezone
from pydantic import ValidationError

from django_ai_sdk.durable import runtime
from django_ai_sdk.errors import ErrorCode, NotFound, UserError
from django_ai_sdk.logger import get_logger
from django_ai_sdk.permissions import (
    Operation,
    PermissionDenied,
    PermissionDomain,
    PermissionsMixin,
    user_pk,
)
from django_ai_sdk.utils import serialize
from django_ai_sdk.workflows.conf import setting
from django_ai_sdk.workflows.definitions import compile_steps, inputs_json_schema
from django_ai_sdk.workflows.listeners import get_listener_registry
from django_ai_sdk.workflows.registry import (
    ADHOC,
    afind,
    definition_of,
    format_issues,
    get_declared_workflows,
    get_stored_workflow_issues,
    get_workflow_issues,
    is_registered,
    validate_definition,
)
from django_ai_sdk.workflows.runner import run_single_step
from django_ai_sdk.workflows.runs import aenqueue_run, queue_run, validate_inputs
from django_ai_sdk.workflows.schemas import APPROVAL_STEP, CronTrigger, WorkflowDefinition
from django_ai_sdk.workflows.steps import ApprovalConfig
from django_ai_sdk.workflows.triggers import (
    FIRE_CRON,
    async_schedules,
    declared_workflows,
    refuse_run_as,
    schedule_name,
    start_cron,
)

logger = get_logger(__name__)

RUN_BLOBS = ("workflow_definition", "inputs")

if TYPE_CHECKING:
    from django.contrib.auth.base_user import AbstractBaseUser
    from django.contrib.auth.models import AnonymousUser

    from django_ai_sdk.workflows.models import StepRun, WorkflowRun

APPROVALS_LIMIT = 200

DISPLAY_ONLY_FIELDS = {"title": True, "steps": {"__all__": {"title"}}}


def validate_submitted_definition(workflow: WorkflowDefinition, *, draft: bool = False) -> None:
    try:
        validate_definition(workflow, draft=draft)
    except ImproperlyConfigured as exc:
        raise UserError(str(exc)) from exc
    refuse_run_as(workflow)


def is_equivalent_definition(definition: WorkflowDefinition, recorded: Any) -> bool:
    try:
        recorded_definition = WorkflowDefinition.model_validate(recorded)
    except ValidationError:
        return False
    return definition.model_dump(exclude=DISPLAY_ONLY_FIELDS) == recorded_definition.model_dump(
        exclude=DISPLAY_ONLY_FIELDS
    )


async def _refuse_changed_workflow(run: WorkflowRun) -> None:
    declared, record = await afind(run.workflow_key)
    if record is not None:
        with contextlib.suppress(ImproperlyConfigured, ValidationError):
            declared = definition_of(record)
    if declared is None:
        raise UserError(f"Workflow {run.workflow_key!r} no longer runs.")
    if not is_equivalent_definition(declared, run.workflow_definition):
        raise UserError(
            f"Workflow {run.workflow_key!r} changed since run {run.pk} started; start a new run."
        )


async def _resync_schedules(key: str) -> None:
    try:
        await async_schedules(key)
    except Exception:
        logger.exception("Could not sync workflow schedules; the worker syncs them on start")


class WorkflowNotReady(UserError):
    """A draft still needs setup, so it neither runs nor switches on."""

    code = ErrorCode.CONFLICT


def get_record_issues(record: Any) -> list[Any]:
    return [issue for issue in get_stored_workflow_issues(record) if issue.code != "invalid"]


def check_workflow_ready(record: Any, issues: list[Any], refused_action: str) -> None:
    if issues:
        raise WorkflowNotReady(
            f"Workflow {record.name or record.slug!r} {refused_action}: it is not ready. "
            f"{format_issues(issues)}"
        )


class DecisionConflict(UserError):
    """The step is not waiting for a decision: decided already, out of time, or stopped."""

    code = ErrorCode.CONFLICT


class WorkflowService(PermissionsMixin):
    domain = PermissionDomain.WORKFLOW

    @classmethod
    async def run(
        cls,
        workflow: WorkflowDefinition,
        *,
        inputs: dict[str, Any] | None = None,
        user: AbstractBaseUser | AnonymousUser | None = None,
    ) -> WorkflowRun:
        """For trusted code, never a client's JSON.

        Unregistered definitions also need MANAGE_WORKFLOW.
        """
        await cls.has_perms(user, Operation.RUN_WORKFLOW, raise_on_deny=True)
        if not is_registered(workflow):
            await cls.has_perms(user, Operation.MANAGE_WORKFLOW, raise_on_deny=True)
        validate_submitted_definition(workflow)
        return await queue_run(workflow, inputs=inputs, user=user, started_by=user)

    @classmethod
    async def start(
        cls,
        key: str,
        *,
        inputs: dict[str, Any] | None = None,
        user: AbstractBaseUser | AnonymousUser | None = None,
    ) -> WorkflowRun:
        """Queue a run of the workflow named `key` (registered wins over stored).

        Raises `Workflow.DoesNotExist` when missing or the caller may not run it.
        """
        from django_ai_sdk.workflows.models import Workflow

        await cls.has_perms(user, Operation.RUN_WORKFLOW, raise_on_deny=True)
        workflow, record = await afind(key)
        if workflow is None and record is None:
            await cls.check_not_draft(key, user)
        if record is not None and await cls.has_perms(
            user, Operation.RUN_WORKFLOW, obj=record, raise_on_deny=False
        ):
            check_workflow_ready(record, get_record_issues(record), "cannot run")
            try:
                workflow = definition_of(record)
            except (ImproperlyConfigured, ValidationError) as exc:
                logger.warning("Stored workflow %r cannot run: %s", key, exc)
                raise UserError(f"Workflow {key!r} cannot run; see the server log.") from exc
        if workflow is None:
            raise Workflow.DoesNotExist
        return await queue_run(workflow, inputs=inputs, user=user, record=record, started_by=user)

    @classmethod
    async def check_not_draft(cls, key: str, user: AbstractBaseUser | AnonymousUser | None) -> None:
        from django_ai_sdk.workflows.models import Workflow

        record = await Workflow.objects.filter(slug=key, active=False).afirst()
        if record is not None and await cls.has_perms(
            user, Operation.RUN_WORKFLOW, obj=record, raise_on_deny=False
        ):
            check_workflow_ready(record, get_record_issues(record), "cannot run")

    @classmethod
    async def resume(
        cls,
        run_id: str,
        *,
        user: AbstractBaseUser | AnonymousUser | None = None,
    ) -> WorkflowRun:
        """Queue a failed or cancelled run again, skipping completed steps.

        Ad-hoc runs also need MANAGE_WORKFLOW, as starting one did.
        """
        from django_ai_sdk.workflows.models import WorkflowRun

        run = await cls._own_run(run_id, user)
        if run.workflow_key == ADHOC:
            await cls.has_perms(user, Operation.MANAGE_WORKFLOW, raise_on_deny=True)
        else:
            await _refuse_changed_workflow(run)
        reopened = await WorkflowRun.objects.filter(
            pk=run.pk,
            status__in=(
                WorkflowRun.Status.FAILED,
                WorkflowRun.Status.CANCELLED,
            ),
        ).aupdate(
            status=WorkflowRun.Status.PENDING,
            error="",
            completed_at=None,
            task_id=None,
            updated_at=Now(),
        )
        if not reopened:
            raise UserError(
                f"Run {run.pk} is {run.status}; only a failed or cancelled run resumes."
            )
        await run.arefresh_from_db()
        await aenqueue_run(run)
        return run

    @classmethod
    async def cancel(
        cls,
        run_id: str,
        *,
        user: AbstractBaseUser | AnonymousUser | None = None,
    ) -> WorkflowRun:
        """Stop a pending or running run; the step in flight finishes and keeps its outcome."""
        from django_ai_sdk.workflows.models import StepRun, WorkflowRun

        run = await cls._own_run(run_id, user)
        waiting = [
            name
            async for name in StepRun.objects.filter(
                run=run, status=StepRun.Status.WAITING
            ).values_list("step_name", flat=True)
        ]
        stopped = await WorkflowRun.objects.filter(
            pk=run.pk, status__in=(WorkflowRun.Status.PENDING, WorkflowRun.Status.RUNNING)
        ).aupdate(
            status=WorkflowRun.Status.CANCELLED,
            error="Cancelled.",
            completed_at=timezone.now(),
            updated_at=Now(),
        )
        if not stopped:
            raise UserError(f"Run {run.pk} is {run.status}; only a pending or running run stops.")
        await StepRun.objects.filter(
            run=run, status__in=(StepRun.Status.RUNNING, StepRun.Status.WAITING)
        ).aupdate(status=StepRun.Status.SKIPPED, detail="cancelled", completed_at=timezone.now())
        if run.task_id:
            # DBOS cancel does not wake a run blocked in recv; an empty decision does.
            for name in waiting:
                await runtime.send(
                    run.task_id,
                    None,
                    topic=f"approval:{name}",
                    idempotency_key=f"{run.task_id}:{name}:cancel",
                )
            await runtime.cancel(run.task_id)
        await run.arefresh_from_db()
        return run

    @classmethod
    async def decide(
        cls,
        run_id: str,
        step: str,
        *,
        approved: bool,
        note: str = "",
        user: AbstractBaseUser | AnonymousUser | None = None,
    ) -> WorkflowRun:
        """Never by the run's own user or starter. First decision wins; later ones raise
        `DecisionConflict`.
        """
        from django_ai_sdk.workflows.models import StepRun, WorkflowRun

        await cls.has_perms(user, Operation.APPROVE_WORKFLOW, raise_on_deny=True)
        run = await WorkflowRun.objects.filter(id=run_id).afirst()
        if run is None or not await cls.has_perms(
            user, Operation.VIEW_WORKFLOW, run, raise_on_deny=False
        ):
            raise WorkflowRun.DoesNotExist
        await cls.has_perms(user, Operation.APPROVE_WORKFLOW, run, raise_on_deny=True)
        if not run.task_id:
            raise UserError(f"Run {run.pk} is not queued yet.")
        by = str(getattr(user, "get_username", lambda: "")() or user_pk(user) or "")
        claimed = await StepRun.objects.filter(
            run=run, step_name=step, status=StepRun.Status.WAITING
        ).aupdate(status=StepRun.Status.RUNNING, detail=f"decided by {by}"[:255])
        if not claimed:
            raise DecisionConflict(f"Step {step!r} of run {run.pk} is not waiting for a decision.")
        decision = {"approved": bool(approved), "by": by, "note": note[:1000]}
        try:
            await runtime.send(
                run.task_id,
                decision,
                topic=f"approval:{step}",
                idempotency_key=f"{run.task_id}:{step}",
            )
        except Exception:
            await StepRun.objects.filter(run=run, step_name=step).aupdate(
                status=StepRun.Status.WAITING, detail=""
            )
            raise
        await run.arefresh_from_db()
        return run

    @classmethod
    async def list_approvals(
        cls,
        *,
        user: AbstractBaseUser | AnonymousUser | None = None,
        limit: int = APPROVALS_LIMIT,
    ) -> list[dict[str, Any]]:
        """The approval steps waiting for a decision `user` may make, oldest first.

        The same checks as `decide`; a user who may not approve gets an empty list.
        """
        from django_ai_sdk.workflows.models import StepRun, WorkflowRun

        if not await cls.has_perms(user, Operation.APPROVE_WORKFLOW, raise_on_deny=False):
            return []
        runs = await sync_to_async(cls.has_queryset_perms)(
            user,
            Operation.VIEW_WORKFLOW,
            queryset=WorkflowRun.objects.filter(
                status=WorkflowRun.Status.RUNNING, task_id__isnull=False
            ),
        )
        waiting_steps = (
            StepRun.objects.filter(status=StepRun.Status.WAITING, run__in=runs.values("pk"))
            .select_related("run", "run__workflow", "run__started_by", "run__user")
            .order_by("started_at", "run__created_at")
        )
        approvals: list[dict[str, Any]] = []
        async for step in waiting_steps:
            run = step.run
            if not await cls.has_perms(user, Operation.VIEW_WORKFLOW, run, raise_on_deny=False):
                continue
            if not await cls.has_perms(user, Operation.APPROVE_WORKFLOW, run, raise_on_deny=False):
                continue
            approvals.append(await get_approval_item(run, step))
            if len(approvals) >= limit:
                break
        return approvals

    @classmethod
    async def list_triggers(
        cls,
        *,
        user: AbstractBaseUser | AnonymousUser | None = None,
    ) -> list[dict[str, Any]]:
        """Every declared trigger, with its schedule's state and its latest run."""
        from django_ai_sdk.workflows.models import WorkflowRun

        await cls.has_perms(user, Operation.VIEW_WORKFLOW, raise_on_deny=True)
        shows_run_as = await cls.has_perms(user, Operation.MANAGE_WORKFLOW, raise_on_deny=False)
        schedules = await _schedules()
        runs = await sync_to_async(cls.has_queryset_perms)(
            user, Operation.VIEW_WORKFLOW, queryset=WorkflowRun.objects.defer(*RUN_BLOBS)
        )
        found: list[dict[str, Any]] = []
        for key, definition, record in await sync_to_async(declared_workflows)():
            for trigger in definition.triggers:
                last = (
                    await runs.filter(workflow_key=key, trigger=f"{trigger.kind}:{trigger.name}")
                    .order_by("-created_at")
                    .afirst()
                )
                schedule = schedules.get(schedule_name(key, trigger.name))
                found.append(
                    {
                        "workflow": key,
                        "workflow_id": str(record.pk) if record else None,
                        "name": trigger.name,
                        "kind": trigger.kind,
                        "cron": getattr(trigger, "cron", ""),
                        "timezone": getattr(trigger, "timezone", ""),
                        "event": getattr(trigger, "event", ""),
                        "run_as": (
                            trigger.run_as or (str(record.created_by_id or "") if record else "")
                        )
                        if shows_run_as
                        else "",
                        "enabled": trigger.enabled,
                        "paused": bool(schedule and schedule["status"] != "ACTIVE"),
                        "next_run_at": _next_run(trigger, schedule),
                        "last_fired_at": schedule["last_fired_at"] if schedule else None,
                        "last_run": last,
                    }
                )
        return found

    @classmethod
    async def set_trigger_paused(
        cls,
        key: str,
        trigger: str,
        *,
        paused: bool,
        user: AbstractBaseUser | AnonymousUser | None = None,
    ) -> None:
        """A deploy keeps the choice."""
        name = await cls._managed_schedule(key, trigger, user)
        dbos = runtime.client()
        await sync_to_async(dbos.pause_schedule if paused else dbos.resume_schedule)(name)

    @classmethod
    async def fire_trigger(
        cls,
        key: str,
        trigger: str,
        *,
        user: AbstractBaseUser | AnonymousUser | None = None,
    ) -> None:
        """The caller is recorded as starter (so cannot approve). Stored runs act as their
        author, so only the author fires them by hand.
        """
        await cls._managed_schedule(key, trigger, user)
        _declared, record = await afind(key)
        if record is not None and str(record.created_by_id or "") != str(user_pk(user) or ""):
            raise PermissionDenied("Only the workflow's author fires its trigger by hand.")
        await start_cron(key, trigger, timezone.now().isoformat(), started_by=user)

    @classmethod
    async def _managed_schedule(
        cls, key: str, trigger: str, user: AbstractBaseUser | AnonymousUser | None
    ) -> str:
        from django_ai_sdk.workflows.models import Workflow

        await cls.has_perms(user, Operation.MANAGE_WORKFLOW, raise_on_deny=True)
        declared, record = await afind(key)
        if record is not None:
            if not await cls.has_perms(
                user, Operation.MANAGE_WORKFLOW, obj=record, raise_on_deny=False
            ):
                raise Workflow.DoesNotExist
            declared = definition_of(record)
        if declared is None or not any(
            isinstance(t, CronTrigger) and t.name == trigger and t.enabled
            for t in declared.triggers
        ):
            raise Workflow.DoesNotExist
        return schedule_name(key, trigger)

    @classmethod
    async def _own_run(
        cls, run_id: str, user: AbstractBaseUser | AnonymousUser | None
    ) -> WorkflowRun:
        from django_ai_sdk.workflows.models import WorkflowRun

        await cls.has_perms(user, Operation.RUN_WORKFLOW, raise_on_deny=True)
        run = await WorkflowRun.objects.filter(id=run_id).afirst()
        if run is None or not await cls.has_perms(
            user, Operation.RUN_WORKFLOW, run, raise_on_deny=False
        ):
            raise WorkflowRun.DoesNotExist
        return run

    @classmethod
    async def list_listeners(
        cls,
        *,
        user: AbstractBaseUser | AnonymousUser | None = None,
    ) -> list[dict[str, str]]:
        await cls.has_perms(user, Operation.MANAGE_WORKFLOW, raise_on_deny=True)
        return [
            {"key": key, "description": listener.description}
            for key, listener in get_listener_registry().items()
        ]

    @classmethod
    async def get_inputs_schema(
        cls,
        workflow_id: str,
        *,
        user: AbstractBaseUser | AnonymousUser | None = None,
    ) -> dict[str, Any] | None:
        """The stored workflow's inputs as a JSON Schema; None if the caller may not see it."""
        from django_ai_sdk.workflows.models import Workflow

        await cls.has_perms(user, Operation.VIEW_WORKFLOW, raise_on_deny=True)
        record = await Workflow.objects.filter(id=workflow_id, active=True).afirst()
        if record is None or not await cls.has_perms(
            user, Operation.VIEW_WORKFLOW, obj=record, raise_on_deny=False
        ):
            return None
        return inputs_json_schema(definition_of(record))

    @classmethod
    async def create(
        cls,
        name: str,
        workflow: WorkflowDefinition,
        *,
        user: AbstractBaseUser | AnonymousUser | None = None,
        active: bool | None = None,
    ) -> Any:
        """Store a workflow. One that still needs setup is saved switched off, as a draft."""
        from django_ai_sdk.workflows.models import Workflow

        await cls.has_perms(user, Operation.MANAGE_WORKFLOW, raise_on_deny=True)
        validate_submitted_definition(workflow, draft=True)
        issues = get_workflow_issues(workflow)
        record = Workflow(
            name=name,
            definition=workflow.model_dump(),
            created_by_id=user_pk(user),
            active=not issues if active is None else active,
        )
        if record.active:
            check_workflow_ready(record, issues, "cannot be switched on")
        await record.asave()
        await _resync_schedules(record.slug)
        return record

    @classmethod
    async def get(
        cls,
        workflow_id: str,
        *,
        user: AbstractBaseUser | AnonymousUser | None = None,
    ) -> Any:
        """The stored definition this caller may manage, raising DoesNotExist otherwise."""
        from django_ai_sdk.workflows.models import Workflow

        record = await Workflow.objects.filter(id=workflow_id).afirst()
        if record is None or not await cls.has_perms(
            user, Operation.MANAGE_WORKFLOW, obj=record, raise_on_deny=False
        ):
            raise Workflow.DoesNotExist
        return record

    @classmethod
    async def update(
        cls,
        workflow_id: str,
        *,
        user: AbstractBaseUser | AnonymousUser | None = None,
        name: str | None = None,
        workflow: WorkflowDefinition | None = None,
        active: bool | None = None,
    ) -> Any:
        """A draft may be saved switched off; switching on, or saving an unfinished
        definition over a workflow that is on, raises `WorkflowNotReady`.
        """
        record = await cls.get(workflow_id, user=user)
        if workflow is not None:
            validate_submitted_definition(workflow, draft=True)
            if active is not False and (active or record.active):
                refused_action = (
                    "cannot be switched on" if active else "is on, so it cannot be saved"
                )
                check_workflow_ready(record, get_workflow_issues(workflow), refused_action)
            record.definition = workflow.model_dump()
            record.created_by_id = user_pk(user)
        if name is not None:
            record.name = name
        if active is not None:
            if active and not record.active:
                if workflow is None:
                    check_workflow_ready(record, get_record_issues(record), "cannot be switched on")
                record.created_by_id = user_pk(user)
            record.active = active
        await record.asave()
        await _resync_schedules(record.slug)
        return record

    @classmethod
    async def test_step(
        cls,
        workflow_id: str,
        step: str,
        *,
        user: AbstractBaseUser | AnonymousUser | None = None,
        workflow: WorkflowDefinition | None = None,
        inputs: dict[str, Any] | None = None,
        earlier: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Run one step of a stored workflow (or of `workflow`, its unsaved edit) on sample
        data. No run is recorded and no listener or trigger fires; the step acts as `user`.
        """
        record = await cls.get(workflow_id, user=user)
        if workflow is None:
            try:
                workflow = WorkflowDefinition.model_validate(record.definition)
            except ValidationError as exc:
                raise UserError("This workflow no longer loads; save it again to fix it.") from exc
        workflow = workflow.model_copy(update={"name": record.slug})
        validate_submitted_definition(workflow, draft=True)
        step_definition = next((s for s in workflow.steps if s.name == step), None)
        if step_definition is None:
            raise NotFound(f"Workflow {record.slug!r} has no step {step!r}.")
        if step_definition.type == APPROVAL_STEP:
            raise UserError("Approval steps can't be tested on their own.")
        if issues := [issue for issue in get_workflow_issues(workflow) if issue.step == step]:
            raise UserError(format_issues(issues))
        try:
            steps = compile_steps(workflow)
        except ImproperlyConfigured as exc:
            raise UserError(str(exc)) from exc
        started = time.perf_counter()
        outcome = await run_single_step(
            steps,
            step,
            earlier=earlier,
            inputs=validate_inputs(workflow, dict(inputs or {})),
            user=user,
            workflow=record.slug,
        )
        return {
            "status": outcome.status,
            "output": serialize(outcome.output),
            "detail": outcome.detail,
            "duration_ms": round((time.perf_counter() - started) * 1000),
        }

    @classmethod
    async def delete(
        cls,
        workflow_id: str,
        *,
        user: AbstractBaseUser | AnonymousUser | None = None,
    ) -> None:
        from django_ai_sdk.workflows.models import Workflow

        record = await cls.get(workflow_id, user=user)
        await Workflow.objects.filter(id=record.id).adelete()
        await _resync_schedules(record.slug)

    @classmethod
    async def list_workflows(
        cls,
        *,
        user: AbstractBaseUser | AnonymousUser | None = None,
        active_only: bool = True,
        limit: int | None = 100,
        offset: int = 0,
    ) -> list[Any]:
        from django_ai_sdk.workflows.models import Workflow

        await cls.has_perms(user, Operation.MANAGE_WORKFLOW, raise_on_deny=True)
        qs = Workflow.objects.all()
        if active_only:
            qs = qs.filter(active=True)
        qs = await sync_to_async(cls.has_queryset_perms)(
            user, Operation.MANAGE_WORKFLOW, queryset=qs
        )
        return [r async for r in qs[offset : offset + limit if limit is not None else None]]

    @classmethod
    async def list_runnable(
        cls,
        *,
        user: AbstractBaseUser | AnonymousUser | None = None,
    ) -> dict[str, WorkflowDefinition]:
        """The workflows `start` would run for `user`, by name: declared ones first, then the
        active stored ones the user may run. A stored row that cannot be parsed is logged and
        left out.
        """
        from django_ai_sdk.workflows.models import Workflow

        await cls.has_perms(user, Operation.RUN_WORKFLOW, raise_on_deny=True)
        runnable = get_declared_workflows()
        async for record in Workflow.objects.filter(active=True).exclude(slug__in=runnable):
            if not await cls.has_perms(
                user, Operation.RUN_WORKFLOW, obj=record, raise_on_deny=False
            ):
                continue
            try:
                runnable[record.slug] = definition_of(record)
            except (ImproperlyConfigured, ValidationError) as exc:
                logger.warning("Stored workflow %r cannot run: %s", record.slug, exc)
        return runnable

    @classmethod
    async def list_runs(
        cls,
        workflow_id: str,
        *,
        user: AbstractBaseUser | AnonymousUser | None = None,
        limit: int | None = 50,
        offset: int = 0,
    ) -> list[Any]:
        from django_ai_sdk.workflows.models import WorkflowRun

        await cls.has_perms(user, Operation.VIEW_WORKFLOW, raise_on_deny=True)
        qs = (
            WorkflowRun.objects.filter(workflow_id=workflow_id)
            .defer(*RUN_BLOBS)
            .order_by("-created_at")
        )
        qs = await sync_to_async(cls.has_queryset_perms)(user, Operation.VIEW_WORKFLOW, queryset=qs)
        return [r async for r in qs[offset : offset + limit if limit is not None else None]]

    @classmethod
    async def get_run(
        cls,
        run_id: str,
        *,
        user: AbstractBaseUser | AnonymousUser | None = None,
        workflow_id: str | None = None,
    ) -> Any | None:
        """One run with its steps, or None. With `workflow_id`, only a run of that workflow."""
        from django_ai_sdk.workflows.models import WorkflowRun

        runs = WorkflowRun.objects.filter(id=run_id)
        if workflow_id is not None:
            runs = runs.filter(workflow_id=workflow_id)
        run = await runs.prefetch_related("steps").afirst()
        if run is None:
            return None
        if not await cls.has_perms(user, Operation.VIEW_WORKFLOW, run, raise_on_deny=False):
            return None
        return run


def get_user_display_name(user: Any) -> str:
    if user is None:
        return ""
    full_name = getattr(user, "get_full_name", lambda: "")()
    return str(full_name or user.get_username())


async def get_approval_item(run: WorkflowRun, step: StepRun) -> dict[str, Any]:
    from django_ai_sdk.workflows.models import StepRun

    definition = run.workflow_definition or {}
    steps_by_name = {s.get("name"): s for s in definition.get("steps", []) if isinstance(s, dict)}
    step_spec = steps_by_name.get(step.step_name, {})
    config = step_spec.get("config") or {}
    try:
        timeout = ApprovalConfig.model_validate(config).timeout_seconds
    except ValidationError:
        timeout = ApprovalConfig().timeout_seconds
    deadline = step.started_at + timedelta(seconds=timeout) if step.started_at else None
    earlier_steps = [
        {
            "step": completed_step.step_name,
            "title": str(steps_by_name.get(completed_step.step_name, {}).get("title") or ""),
            "output": completed_step.output,
        }
        async for completed_step in StepRun.objects.filter(
            run=run, sequence__lt=step.sequence, status=StepRun.Status.COMPLETED
        ).order_by("sequence")
    ]
    workflow = run.workflow
    return {
        "run_id": str(run.pk),
        "workflow_id": str(run.workflow_id) if run.workflow_id else None,
        "workflow_key": run.workflow_key,
        "workflow_title": str(definition.get("title") or (workflow.name if workflow else "")),
        "step": step.step_name,
        "step_title": str(step_spec.get("title") or ""),
        "question": str(config.get("prompt") or "") or step.detail,
        "inputs": run.inputs or {},
        "earlier_steps": earlier_steps,
        "trigger": run.trigger,
        "started_by": get_user_display_name(run.started_by),
        "acts_as": get_user_display_name(run.user),
        "started_at": (run.started_at or run.created_at).isoformat(),
        "waiting_since": step.started_at.isoformat() if step.started_at else None,
        "deadline": deadline.isoformat() if deadline else None,
    }


async def _schedules() -> dict[str, Any]:
    return {
        schedule["schedule_name"]: schedule
        for schedule in await runtime.client().list_schedules_async()
        if schedule["workflow_name"] == FIRE_CRON
    }


def _next_run(trigger: Any, schedule: dict[str, Any] | None) -> str | None:
    if (
        not isinstance(trigger, CronTrigger)
        or schedule is None
        or schedule["status"] != "ACTIVE"
        or not setting("SCHEDULES_ENABLED")
    ):
        return None
    from croniter import croniter

    now = datetime.now(ZoneInfo(trigger.timezone))
    return croniter(trigger.cron, now).get_next(datetime).astimezone(UTC).isoformat()


start_workflow = async_to_sync(WorkflowService.start)
resume_workflow_run = async_to_sync(WorkflowService.resume)
cancel_workflow_run = async_to_sync(WorkflowService.cancel)
decide_workflow_step = async_to_sync(WorkflowService.decide)
list_workflow_triggers = async_to_sync(WorkflowService.list_triggers)
list_workflow_approvals = async_to_sync(WorkflowService.list_approvals)
set_workflow_trigger_paused = async_to_sync(WorkflowService.set_trigger_paused)
fire_workflow_trigger = async_to_sync(WorkflowService.fire_trigger)
list_workflow_listeners = async_to_sync(WorkflowService.list_listeners)
create_workflow = async_to_sync(WorkflowService.create)
update_workflow = async_to_sync(WorkflowService.update)
delete_workflow = async_to_sync(WorkflowService.delete)
test_workflow_step = async_to_sync(WorkflowService.test_step)
get_workflow = async_to_sync(WorkflowService.get)
list_workflows = async_to_sync(WorkflowService.list_workflows)
list_runnable_workflows = async_to_sync(WorkflowService.list_runnable)
list_workflow_runs = async_to_sync(WorkflowService.list_runs)
get_workflow_run = async_to_sync(WorkflowService.get_run)

__all__ = ["DecisionConflict", "WorkflowNotReady", "WorkflowService"]
