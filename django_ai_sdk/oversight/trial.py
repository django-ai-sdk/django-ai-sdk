from __future__ import annotations

from dataclasses import dataclass, field, replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from django_ai_sdk.oversight.guard import TurnGuard
from django_ai_sdk.oversight.guard.request import TurnRequest
from django_ai_sdk.oversight.guard.stages import StageResult
from django_ai_sdk.oversight.policy import ResolvedPolicy
from django_ai_sdk.oversight.reflection import judge_reflect_stage
from django_ai_sdk.oversight.types import Outcome, Stage, ToolCall

if TYPE_CHECKING:
    from collections.abc import Sequence

    from django.contrib.auth.base_user import AbstractBaseUser
    from django.contrib.auth.models import AnonymousUser

    from django_ai_sdk.oversight.guard.judging import Matched


@dataclass
class DryRunResult:
    policy: str
    stages: list[StageResult] = field(default_factory=list)
    blocked_stage: str = ""
    outcome: Outcome = Outcome.ALLOWED
    report_outcome: Outcome = Outcome.ALLOWED

    def stage(self, name: Stage | str) -> StageResult:
        """The last result for stage `name`; KeyError if never reached."""
        for result in reversed(self.stages):
            if result.stage == name:
                return result
        raise KeyError(name)

    @property
    def matched(self) -> list[Matched]:
        return [m for s in self.stages for m in s.matched]


async def dry_run(
    policy: ResolvedPolicy,
    *,
    question: str,
    answer: str = "",
    tool_calls: Sequence[ToolCall | dict[str, Any]] | None = None,
    user: AbstractBaseUser | AnonymousUser | None = None,
) -> DryRunResult:
    """Run `policy` over one exchange as a turn would, then reflect, without recording it."""
    if not isinstance(policy, ResolvedPolicy):
        raise TypeError(
            f"dry_run takes a ResolvedPolicy, not {policy!r}: "
            "dry_run(await resolve_policy(name), ...)"
        )
    turn = TurnRequest(agent=SimpleNamespace(name="Dry run"), channel="dry_run", user=user)
    guard = TurnGuard.under_policy(policy, turn, messages=None, input=question)
    guard.recording = False
    result = DryRunResult(policy=policy.name)

    def add_stage(stage_result: StageResult) -> None:
        """Give the stage what the guard found since the stages before it."""
        answered = sum(len(s.answered) for s in result.stages)
        matched = len(result.matched)
        result.stages.append(
            replace(
                stage_result, answered=guard.answered[answered:], matched=guard.matched[matched:]
            )
        )

    gate = await guard.gate()
    add_stage(gate)
    if gate.blocked:
        result.blocked_stage = str(Stage.GATE)

    if not result.blocked_stage:
        for raw in tool_calls or []:
            call = raw if isinstance(raw, ToolCall) else ToolCall.model_validate(raw)
            message = await guard.tool_call(call)
            guard.context.tool_calls.append(call)
            tool_result = StageResult(stage=Stage.TOOL, tool=call.name)
            if message:
                tool_result.block(message)
            add_stage(tool_result)

    if not result.blocked_stage and answer:
        finish = await guard.finish(answer)
        add_stage(finish)
        if finish.blocked:
            result.blocked_stage = str(Stage.FINISH)

    await _run_reflect_stage(guard, policy)
    add_stage(StageResult(stage=Stage.REFLECT))

    result.outcome = guard.outcome
    result.report_outcome = guard.report_outcome
    return result


async def _run_reflect_stage(guard: TurnGuard, resolved: ResolvedPolicy) -> None:
    retry = {item.lens.name for item in guard.answered if item.needs_retry}
    answered, matched, _masks = await judge_reflect_stage(
        resolved,
        guard.context,
        retry,
        {m.rule.name for m in guard.matched},
        outcome=guard.outcome,
        sample=False,
    )
    guard.answered.extend(answered)
    guard.matched.extend(matched)
