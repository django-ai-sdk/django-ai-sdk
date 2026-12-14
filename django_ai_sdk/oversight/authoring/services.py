from __future__ import annotations

from typing import TYPE_CHECKING, Any

from asgiref.sync import sync_to_async
from django.db import IntegrityError, transaction

from django_ai_sdk.agents.registry import registry
from django_ai_sdk.errors import UserError
from django_ai_sdk.oversight.agents import attribute_policy
from django_ai_sdk.oversight.authoring.apps import authoring_setting
from django_ai_sdk.oversight.authoring.definitions import (
    INLINE_JUDGES,
    PRESET_ARGS,
    DefinitionError,
    check_definition,
    is_authored,
)
from django_ai_sdk.oversight.authoring.loader import load_authored_policies, loaded_policies
from django_ai_sdk.oversight.authoring.schemas import (
    CatalogOut,
    PolicyIn,
    PolicyOut,
    ResolvedLensOut,
    ResolvedPolicyOut,
    ResolvedRuleOut,
    StageOut,
    TryIn,
    TryOut,
)
from django_ai_sdk.oversight.conf import setting as oversight_setting
from django_ai_sdk.oversight.judges.base import alias_table, judge_label, registered_judges
from django_ai_sdk.oversight.lenses import answer_options
from django_ai_sdk.oversight.permissions import OversightAccess, reader_id
from django_ai_sdk.oversight.registry import (
    find_policy_class,
    get_policies,
    get_resolved_policy,
    run_policy_loaders,
)
from django_ai_sdk.oversight.rules import ACTION_KINDS, META_OPS, OPS
from django_ai_sdk.oversight.trial import dry_run
from django_ai_sdk.oversight.types import Mode, Stage, Subject
from django_ai_sdk.permissions import ConflictError, Operation

if TYPE_CHECKING:
    from collections.abc import Callable

    from django_ai_sdk.oversight.authoring.models import AuthoredPolicy
    from django_ai_sdk.oversight.policy import ResolvedPolicy
    from django_ai_sdk.types import UserType

VIEW = Operation.VIEW_OVERSIGHT_AUTHORING
AUTHOR = Operation.AUTHOR_OVERSIGHT


class AuthoringService(OversightAccess):
    @classmethod
    async def catalog(cls, *, user: UserType) -> CatalogOut:
        await cls.has_perms(user, VIEW)
        await run_policy_loaders()
        return CatalogOut(
            presets={name: sorted(args) for name, args in sorted(PRESET_ARGS.items())},
            answers=dict(sorted(answer_options().items())),
            judges=sorted({*alias_table(), *registered_judges()}),
            judge_kinds={kind: sorted(args) for kind, args in sorted(INLINE_JUDGES.items())},
            actions=sorted(ACTION_KINDS),
            modes=[str(m) for m in Mode],
            operators=sorted({*OPS, *META_OPS}),
            stages=[str(s) for s in Stage],
            subjects=[str(s) for s in Subject],
            policies=[
                {"name": name, "label": policy.label or name, "origin": policy.origin}
                for name, policy in sorted(get_policies().items())
            ],
            must_extend=list(authoring_setting("MUST_EXTEND")),
        )

    @classmethod
    async def list_policies(cls, *, user: UserType) -> list[PolicyOut]:
        from django_ai_sdk.oversight.authoring.models import AuthoredPolicy

        await cls.has_perms(user, VIEW)
        await run_policy_loaders()
        return [_policy_out(row) async for row in AuthoredPolicy.objects.order_by("name")]

    @classmethod
    async def get_policy(cls, name: str, *, user: UserType) -> PolicyOut | None:
        from django_ai_sdk.oversight.authoring.models import AuthoredPolicy

        await cls.has_perms(user, VIEW)
        await run_policy_loaders()
        row = await AuthoredPolicy.objects.filter(name=name).afirst()
        return _policy_out(row) if row else None

    @classmethod
    async def get_resolved_policy(cls, name: str, *, user: UserType) -> ResolvedPolicyOut | None:
        """Any policy as it runs, inherited parts included, each with the policy it comes from."""
        await cls.has_perms(user, VIEW)
        await run_policy_loaders()
        resolved = await get_resolved_policy(name)
        if resolved is None:
            return None
        return _resolved_out(resolved)

    @classmethod
    async def save_policy(cls, name: str, change: PolicyIn, *, user: UserType) -> PolicyOut:
        """Create or replace `name`'s definition. UserError if invalid."""
        definition = change.model_dump()

        def replace(row: AuthoredPolicy) -> None:
            for key, value in definition.items():
                setattr(row, key, value)

        saved = await _change_policy(name, user, replace, create=True)
        assert saved is not None
        return saved

    @classmethod
    async def set_active(cls, name: str, is_active: bool, *, user: UserType) -> PolicyOut | None:
        return await _change_policy(name, user, lambda row: setattr(row, "is_active", is_active))

    @classmethod
    async def set_rule_mode(
        cls, name: str, rule: str, mode: Mode, *, user: UserType
    ) -> PolicyOut | None:
        """Only the policy's own rules; an inherited one raises UserError."""

        def change(row: AuthoredPolicy) -> None:
            row.rules = _set_values(row.rules, rule, "rule", {"mode": str(mode)})

        return await _change_policy(name, user, change)

    @classmethod
    async def set_lens_enabled(
        cls, name: str, lens: str, enabled: bool, *, user: UserType
    ) -> PolicyOut | None:
        def change(row: AuthoredPolicy) -> None:
            row.lenses = _set_values(row.lenses, lens, "lens", {"enabled": enabled})

        return await _change_policy(name, user, change)

    @classmethod
    async def delete_policy(cls, name: str, *, user: UserType) -> bool:
        """Refused while an agent or DEFAULT_POLICY names it."""
        await cls.has_perms(user, AUTHOR)
        return await sync_to_async(_delete_unused_policy)(name)

    @classmethod
    async def try_policy(cls, name: str, run: TryIn, *, user: UserType) -> TryOut:
        """Dry-run a draft or the saved policy; nothing is recorded, but judges run for real."""
        from django_ai_sdk.oversight.authoring.models import AuthoredPolicy

        await cls.has_perms(user, AUTHOR)
        await run_policy_loaders()
        if run.definition is not None:
            definition = run.definition.model_dump()
        else:
            saved = await AuthoredPolicy.objects.filter(name=name).afirst()
            if saved is None:
                raise UserError(f"No authored policy {name!r} to try: send a definition.")
            definition = saved.get_definition()
        try:
            _, resolved = await sync_to_async(check_definition)(name, definition)
        except DefinitionError as exc:
            raise UserError(f"This policy does not check: {exc}") from None
        result = await dry_run(
            resolved, question=run.question, answer=run.answer, tool_calls=run.tool_calls, user=user
        )
        return TryOut(
            outcome=str(result.outcome),
            report_outcome=str(result.report_outcome),
            ended_stage=result.blocked_stage,
            stages=[
                StageOut(
                    stage=str(stage.stage),
                    blocked=stage.blocked,
                    message=stage.message,
                    text=stage.text,
                    tool=stage.tool,
                    answers={k: v.model_dump(mode="json") for k, v in stage.answers.items()},
                    rules=stage.rules,
                )
                for stage in result.stages
            ],
        )


async def _change_policy(
    name: str, user: UserType, change: Callable[[AuthoredPolicy], None], *, create: bool = False
) -> PolicyOut | None:
    await AuthoringService.has_perms(user, AUTHOR)
    row = await sync_to_async(_save_definition)(name, change, user, create=create)
    return _policy_out(row) if row else None


def _save_definition(
    name: str,
    mutate: Callable[[AuthoredPolicy], None],
    user: UserType,
    *,
    create: bool = False,
) -> AuthoredPolicy | None:
    from django_ai_sdk.oversight.authoring.models import AuthoredPolicy

    try:
        with transaction.atomic():
            row = AuthoredPolicy.objects.select_for_update().filter(name=name).first()
            if row is None and not create:
                return None
            row = row or AuthoredPolicy(name=name)
            mutate(row)
            load_authored_policies()
            try:
                check_definition(name, row.get_definition())
            except DefinitionError as exc:
                raise UserError(f"This policy cannot be saved: {exc}") from None
            row.updated_by_id = reader_id(user)
            row.save()
    except IntegrityError:
        raise ConflictError(f"Policy {name!r} was created at the same time. Try again.") from None
    load_authored_policies()
    return row


def _delete_unused_policy(name: str) -> bool:
    from django_ai_sdk.oversight.authoring.models import AuthoredPolicy

    with transaction.atomic():
        row = AuthoredPolicy.objects.select_for_update().filter(name=name).first()
        if row is None:
            return False
        users = _dependents(name)
        if users:
            raise UserError(f"{name!r} is still used: {'; '.join(users)}.")
        row.delete()
    load_authored_policies()
    return True


def _set_values(
    items: list[dict[str, Any]], name: str, what: str, values: dict[str, Any]
) -> list[dict[str, Any]]:
    if not any(item.get("name") == name for item in items):
        raise UserError(f"No {what} {name!r} of its own: a {what} it extends changes only in code.")
    return [{**item, **values} if item.get("name") == name else item for item in items]


def _dependents(name: str) -> list[str]:
    found: list[str] = []
    if oversight_setting("DEFAULT_POLICY") == name:
        found.append("it is DEFAULT_POLICY")
    named = []
    for agent_id, agent in sorted(registry.all().items()):
        try:
            chosen = attribute_policy(agent)
            if chosen.source == "agent" and chosen.name == name:
                named.append(agent_id)
        except TypeError:
            continue
    if named:
        found.append(f"agents {named} name it in code")
    return found


def _resolved_out(resolved: ResolvedPolicy) -> ResolvedPolicyOut:
    return ResolvedPolicyOut(
        name=resolved.name,
        label=str(resolved.label or resolved.name),
        description=str(resolved.description or ""),
        origin=resolved.origin,
        extends=list(resolved.extends),
        lenses=[
            ResolvedLensOut(
                name=lens.name,
                label=str(lens.label or ""),
                question=str(lens.question or ""),
                subject=lens.subject,
                stages=list(lens.stages),
                answer=lens.answer.kind,
                answer_options=lens.answer.describe(),
                judges=[judge_label(spec) for spec in lens.usable_judges()],
                min_confidence=lens.min_confidence,
                enabled=lens.enabled,
                source=resolved.sources.get(f"lens:{lens.name}", resolved.name),
            )
            for lens in resolved.lenses.values()
        ],
        rules=[
            ResolvedRuleOut(
                name=rule.name,
                description=str(rule.description or ""),
                when=rule.when.to_dict(),
                then=[action.to_dict() for action in rule.then],
                mode=rule.mode or Mode.REPORT,
                notice=str(rule.notice or ""),
                source=resolved.sources.get(f"rule:{rule.name}", resolved.name),
            )
            for rule in resolved.rules.values()
        ],
    )


def _policy_out(row: AuthoredPolicy) -> PolicyOut:
    return PolicyOut(
        name=row.name,
        **row.get_definition(),
        is_active=row.is_active,
        loaded=loaded_policies.loaded.get(row.name) == row.updated_at
        and is_authored(find_policy_class(row.name)),
        error=loaded_policies.broken.get(row.name, ""),
        updated_by=row.updated_by_id,
        updated_at=row.updated_at,
    )
