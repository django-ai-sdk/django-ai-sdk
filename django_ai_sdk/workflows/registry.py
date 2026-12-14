from __future__ import annotations

from typing import TYPE_CHECKING

from django.core.exceptions import ImproperlyConfigured
from django.utils.text import slugify

from django_ai_sdk.logger import get_logger
from django_ai_sdk.workflows.schemas import AGENT_STEP, APPROVAL_STEP, SetupIssue

if TYPE_CHECKING:
    from django_ai_sdk.workflows.listeners import RunListener
    from django_ai_sdk.workflows.models import Workflow
    from django_ai_sdk.workflows.schemas import (
        FieldDefinition,
        ListenerDefinition,
        WorkflowDefinition,
    )

logger = get_logger(__name__)

NAME_MAX_LENGTH = 100

ADHOC = "adhoc"

_registry: dict[str, WorkflowDefinition] = {}

_invalid: dict[str, str] = {}


def register_workflow(definition: WorkflowDefinition) -> WorkflowDefinition:
    """Register a WorkflowDefinition unless it cannot run; return it unchanged either way."""
    try:
        validate_name(definition.name)
        validate_definition(definition)
    except ImproperlyConfigured as exc:
        _invalid[definition.name or "<unnamed>"] = str(exc)
        logger.warning("Workflow not registered: %s", exc)
        return definition

    _invalid.pop(definition.name, None)
    existing = _registry.get(definition.name)
    if existing is not None and existing != definition:
        logger.warning(
            "Workflow %r is declared twice with different definitions — only one is "
            "reachable under that name, and which one depends on app-loading order. "
            "Give one of them a different `name`.",
            definition.name,
        )
    _registry[definition.name] = definition
    return definition


def validate_name(name: str) -> None:
    if not name:
        raise ImproperlyConfigured(
            "A workflow must have a non-empty `name` — it is the registry key."
        )
    if name == ADHOC:
        raise ImproperlyConfigured(
            f"Workflow name {ADHOC!r} is reserved for runs of a definition that is "
            f"neither stored nor registered. Pick another name."
        )
    expected = slugify(name)[:NAME_MAX_LENGTH]
    if name != expected:
        raise ImproperlyConfigured(
            f"Workflow name {name!r} is not a slug, so a Workflow row could never "
            f"collide with it. Use {expected!r}."
        )


def get_workflow_issues(definition: WorkflowDefinition) -> list[SetupIssue]:
    """What a stored draft still needs before it runs: agents to pick, questions to ask."""
    issues: list[SetupIssue] = []
    for step in definition.steps:
        step_label = step.title or step.name
        if step.type == AGENT_STEP and not step.agent_id:
            issues.append(
                SetupIssue(
                    step=step.name,
                    field="agent_id",
                    code="needs_agent",
                    message=f"Step {step_label!r} needs an agent.",
                )
            )
        if step.type == APPROVAL_STEP and not str(step.config.get("prompt") or "").strip():
            issues.append(
                SetupIssue(
                    step=step.name,
                    field="config.prompt",
                    code="needs_question",
                    message=f"Step {step_label!r} needs a question for the approver.",
                )
            )
    return issues


def format_issues(issues: list[SetupIssue]) -> str:
    return " ".join(issue.message for issue in issues)


def validate_definition(definition: WorkflowDefinition, *, draft: bool = False) -> None:
    """Raise ImproperlyConfigured if `definition` is broken. A `draft` may still lack agents."""
    from django_ai_sdk.workflows.definitions import get_step_registry
    from django_ai_sdk.workflows.listeners import get_listener_registry
    from django_ai_sdk.workflows.runner import validate_steps

    label = f"Workflow {definition.name!r}"
    if not draft:
        for index, step in enumerate(definition.steps):
            if step.type == AGENT_STEP and not step.agent_id:
                raise ImproperlyConfigured(
                    f"{label} step {index} ({step.name!r}) is an agent step without an agent_id."
                )
    validate_steps(definition.steps, label=label)
    _compiles(
        f"Inputs_{definition.name or 'workflow'}",
        definition.input_fields,
        f"{label} input_fields",
    )

    step_types = get_step_registry()
    listener_types = get_listener_registry()
    declared_inputs = set(definition.input_fields)

    for index, step in enumerate(definition.steps):
        where = f"{label} step {index} ({step.name!r})"
        if step.type != AGENT_STEP:
            if step.type not in step_types:
                raise ImproperlyConfigured(
                    f"{where} has type {step.type!r}, which is not in "
                    f"AI_SDK_WORKFLOWS['STEPS']. Registered: {sorted(step_types) or 'none'}."
                )
            try:
                step_types[step.type].validate_config(step.config)
            except (TypeError, ValueError) as exc:
                raise ImproperlyConfigured(
                    f"{where} has a config its step type refuses: {exc}"
                ) from exc
        history = sorted(name for name in step.history if name not in declared_inputs)
        if history:
            raise ImproperlyConfigured(
                f"{where} sends history {history}, which input_fields does not "
                f"declare. Declared: {sorted(declared_inputs) or 'none'}."
            )
        _compiles(f"Output_{step.name}", step.output_fields, f"{where} output_fields")
        _validate_listeners(step.listeners, where, listener_types)

    _validate_listeners(definition.listeners, label, listener_types)
    _validate_triggers(definition, label)


def _validate_triggers(definition: WorkflowDefinition, label: str) -> None:
    from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

    from django_ai_sdk.workflows.schemas import CronTrigger

    declared = set(definition.input_fields)
    for trigger in definition.triggers:
        where = f"{label} trigger {trigger.name!r}"
        if declared and (extra := sorted(set(trigger.inputs) - declared)):
            raise ImproperlyConfigured(
                f"{where} fills inputs {extra}, which input_fields does not declare. "
                f"Declared: {sorted(declared)}."
            )
        if not isinstance(trigger, CronTrigger):
            continue
        if len(trigger.cron.split()) != 5 or not _cron_is_valid(trigger.cron):
            raise ImproperlyConfigured(
                f"{where} has cron {trigger.cron!r}, which is not a 5-field cron expression "
                "(minute hour day-of-month month day-of-week)."
            )
        try:
            ZoneInfo(trigger.timezone)
        except (ZoneInfoNotFoundError, ValueError) as exc:
            raise ImproperlyConfigured(
                f"{where} has timezone {trigger.timezone!r}, which is not an IANA zone such "
                "as 'Europe/Amsterdam'."
            ) from exc


def _cron_is_valid(expression: str) -> bool:
    try:
        from croniter import croniter
    except ImportError:  # pragma: no cover - croniter comes with the dbos extra
        return True
    return bool(croniter.is_valid(expression))


def _compiles(name: str, fields: dict[str, FieldDefinition], where: str) -> None:
    from django_ai_sdk.workflows.definitions import model_from_fields

    if not fields:
        return
    try:
        model_from_fields(name, fields)
    except Exception as exc:
        raise ImproperlyConfigured(f"{where} cannot compile: {exc}") from exc


def _validate_listeners(
    listeners: list[ListenerDefinition], where: str, listener_types: dict[str, type[RunListener]]
) -> None:
    for listener in listeners:
        if listener.type not in listener_types:
            raise ImproperlyConfigured(
                f"{where} names listener {listener.type!r}, which is not in "
                f"AI_SDK_WORKFLOWS['LISTENERS']. Registered: {sorted(listener_types) or 'none'}."
            )
        try:
            listener_types[listener.type].validate_config(listener.config)
        except (TypeError, ValueError) as exc:
            raise ImproperlyConfigured(
                f"{where} listener {listener.type!r} has a config it refuses: {exc}"
            ) from exc


def is_registered(definition: WorkflowDefinition) -> bool:
    return bool(definition.name) and _registry.get(definition.name) == definition


def get_declared_workflows() -> dict[str, WorkflowDefinition]:
    return dict(_registry)


def get_invalid_workflows() -> dict[str, str]:
    return dict(_invalid)


async def aget_workflow(name: str) -> WorkflowDefinition | None:
    declared, row = await afind(name)
    return declared if row is None else definition_of(row)


async def afind(name: str) -> tuple[WorkflowDefinition | None, Workflow | None]:
    from django_ai_sdk.workflows.models import Workflow

    declared = _registry.get(name)
    if declared is not None:
        return declared, None
    return None, await Workflow.objects.filter(slug=name, active=True).afirst()


def definition_of(row: Workflow) -> WorkflowDefinition:
    """Parse and validate a stored workflow, named by its slug."""
    from django_ai_sdk.workflows.schemas import WorkflowDefinition

    definition = WorkflowDefinition.model_validate({**row.definition, "name": row.slug})
    validate_definition(definition, draft=True)
    if issues := get_workflow_issues(definition):
        raise ImproperlyConfigured(
            f"Workflow {row.slug!r} is not ready to run. {format_issues(issues)}"
        )
    return definition


def get_stored_workflow_issues(row: Workflow) -> list[SetupIssue]:
    """The setup issues of a stored row; one `invalid` issue if it no longer loads."""
    from pydantic import ValidationError

    from django_ai_sdk.workflows.schemas import WorkflowDefinition

    try:
        definition = WorkflowDefinition.model_validate({**row.definition, "name": row.slug})
        validate_definition(definition, draft=True)
    except (ImproperlyConfigured, ValidationError) as exc:
        logger.warning("Stored workflow %r does not load: %s", row.slug, exc)
        return [
            SetupIssue(
                field="definition",
                code="invalid",
                message="This workflow no longer loads; save it again to fix it.",
            )
        ]
    return get_workflow_issues(definition)


def reset_registry() -> None:
    _registry.clear()
    _invalid.clear()


__all__ = [
    "ADHOC",
    "NAME_MAX_LENGTH",
    "afind",
    "aget_workflow",
    "definition_of",
    "format_issues",
    "get_declared_workflows",
    "get_invalid_workflows",
    "get_stored_workflow_issues",
    "get_workflow_issues",
    "is_registered",
    "register_workflow",
    "reset_registry",
    "validate_definition",
    "validate_name",
]
