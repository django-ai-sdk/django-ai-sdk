from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from django_ai_sdk.logger import get_logger
from django_ai_sdk.oversight.judges.base import (
    Unbuilt,
    ask_judge,
    build_judges,
    is_unavailable,
    sampled,
)
from django_ai_sdk.oversight.judges.classifier import batched
from django_ai_sdk.oversight.types import (
    INLINE_STAGES,
    Answer,
    Mode,
    Outcome,
    Stage,
    Subject,
    rank,
    worst_outcome,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping, Sequence
    from collections.abc import Set as AbstractSet

    from django_ai_sdk.oversight.judges.base import Judge
    from django_ai_sdk.oversight.lenses import Lens
    from django_ai_sdk.oversight.policy import ResolvedPolicy
    from django_ai_sdk.oversight.rules import Action, Rule
    from django_ai_sdk.oversight.types import TurnContext

    ActAs = Callable[[Rule, list[Action]], list[Action]]

logger = get_logger(__name__)

STAGE_ORDER = tuple(Stage)


@dataclass
class Answered:
    lens: Lens
    stage: Stage
    answer: Answer
    failed: bool = False
    on_other_text: bool = False

    @property
    def errored(self) -> bool:
        return self.failed or bool(self.answer.error)

    @property
    def needs_retry(self) -> bool:
        return should_retry(self.answer.error, [step.error for step in self.answer.trail])

    @property
    def about_turn(self) -> bool:
        return not self.on_other_text and self.lens.subject is not Subject.TOOL_CALL


NO_JUDGE = "no judge can run here"

FAIL_CLOSED_ACTIONS = frozenset({"block", "mask", "restrict_tools"})


@dataclass
class Matched:
    rule: Rule
    stage: Stage
    acted: list[Action] = field(default_factory=list)
    on_other_text: bool = False
    failed: bool = False

    def outcome(self, *, report: bool = False) -> Outcome:
        actions = self.rule.then if report else self.acted
        return worst_outcome(*(a.outcome for a in actions))


@dataclass
class Verdict:
    """What a stage's lenses answered and which rules matched."""

    answered: list[Answered]
    matched: list[Matched]


async def answer_lens(
    lens: Lens,
    context: TurnContext,
    stage: Stage,
    *,
    sample: bool = True,
    progress: list[Answer] | None = None,
    judges: list[Judge | Unbuilt] | None = None,
) -> Answer | None:
    """`judges` are the lens's built judges; without them they are built here."""
    if not lens.applies(context):
        return None
    if (
        sample
        and stage not in INLINE_STAGES
        and not sampled(f"{context.turn_id}:{lens.name}", lens.sample)
    ):
        return None
    if judges is None:
        judges = build_judges(lens.usable_judges())
    if not judges:
        return None
    answer = await _first_sure(judges, lens, context, progress if progress is not None else [])
    if answer is None and all(_cannot_answer(judge, lens) for judge in judges):
        return Answer(error=NO_JUDGE)
    return answer


def _cannot_answer(judge: Judge | Unbuilt, lens: Lens) -> bool:
    if isinstance(judge, Unbuilt):
        return False
    try:
        return bool(judge.missing()) or not judge.answers(lens)
    except Exception:
        return False


async def _first_sure(
    judges: list[Judge | Unbuilt], lens: Lens, context: TurnContext, asked: list[Answer]
) -> Answer | None:
    for judge in judges:
        result = await ask_judge(judge, lens, context)
        if result is None:
            continue
        if lens.is_final(result):
            result.trail = list(asked)
            asked.append(result)
            return result
        asked.append(result)
    if not any(a.ok for a in asked):
        return asked[-1] if asked else None
    return _last_usable(asked)


def _ended_unsure(lens: Lens, answer: Answer | None, asked: list[Answer]) -> bool:
    if answer is None or not answer.ok or lens.is_final(answer):
        return False
    last = asked[-1] if asked else None
    return last is not None and bool(last.error)


def should_retry(error: str, trail_errors: Sequence[str] = ()) -> bool:
    last_error = trail_errors[-1] if trail_errors else ""
    return any(e == "deadline" or is_unavailable(e) for e in (error, last_error))


async def answer_lenses(
    lenses: list[Lens],
    context: TurnContext,
    stage: Stage,
    *,
    deadline_ms: float | None = None,
    sample: bool = True,
    policy: ResolvedPolicy | None = None,
) -> list[Answered]:
    """`policy` keeps the judges it builds for its lenses; without one they are built per ask."""
    if not lenses:
        return []
    tasks: dict[asyncio.Future, tuple[Lens, list[Answer]]] = {}
    # Tasks copy the batch context when created, so it can close before they run.
    with batched(deadline_ms):
        for lens in lenses:
            progress: list[Answer] = []
            task = asyncio.ensure_future(
                answer_lens(
                    lens,
                    context,
                    stage,
                    sample=sample,
                    progress=progress,
                    judges=policy.judges_for(lens) if policy is not None else None,
                )
            )
            tasks[task] = (lens, progress)
    try:
        done, pending = await asyncio.wait(
            tasks, timeout=deadline_ms / 1000 if deadline_ms else None
        )
    except asyncio.CancelledError:
        await cancel_all(tasks)
        raise
    await cancel_all(pending)
    answered: list[Answered] = []
    for task in pending:
        lens, progress = tasks[task]
        answer = _last_usable(progress, Answer(error="deadline"))
        failed = _ended_unsure(lens, answer, answer.trail)
        answered.append(Answered(lens, stage, answer, failed=failed))
    for task in done:
        lens, progress = tasks[task]
        try:
            answer = task.result()
        except Exception as exc:
            logger.opt(exception=exc).warning("Lens {} failed", lens.name)
            answer = Answer(error=type(exc).__name__)
        if answer is not None:
            failed = _ended_unsure(lens, answer, progress)
            answered.append(Answered(lens, stage, answer, failed=failed))
    order = {lens.name: index for index, lens in enumerate(lenses)}
    return sorted(answered, key=lambda o: order[o.lens.name])


async def cancel_all(tasks: Iterable[asyncio.Future]) -> None:
    running = [task for task in tasks if not task.done()]
    for task in running:
        task.cancel()
    if running:
        await asyncio.gather(*running, return_exceptions=True)


def _last_usable(asked: list[Answer], *extra: Answer) -> Answer:
    kept = next((a for a in reversed(asked) if a.ok), None)
    if kept is None:
        return extra[0]
    return kept.model_copy(update={"trail": [*(a for a in asked if a is not kept), *extra]})


def _still_to_answer(policy: ResolvedPolicy, name: str, stage: Stage, answered: set[str]) -> bool:
    lens = policy.lenses.get(name)
    if lens is None or not lens.enabled or name in answered:
        return False
    here = rank(STAGE_ORDER, stage)
    return any(rank(STAGE_ORDER, s) > here for s in lens.stages)


def match_rules(
    policy: ResolvedPolicy,
    answers: dict[str, Answer],
    stage: Stage,
    *,
    done: AbstractSet[str],
    errored: AbstractSet[str] = frozenset(),
    fail_closed: bool = False,
    act_as: ActAs | None = None,
) -> list[Matched]:
    answered = set(answers) | set(errored)
    answers = {
        name: answer.model_copy(update={"value": None}) if name in errored else answer
        for name, answer in answers.items()
    }
    matched: list[Matched] = []
    for rule in policy.active_rules():
        if rule.name in done:
            continue
        reads = rule.lenses()
        acted = (
            [a for a in rule.ordered_actions() if stage in a.effective]
            if rule.mode is Mode.ENFORCE
            else []
        )
        if act_as is not None and rule.mode is Mode.ENFORCE:
            acted = act_as(rule, acted)
        reads_tool_call = any(
            (lens := policy.lenses.get(name)) is not None and lens.subject is Subject.TOOL_CALL
            for name in reads
        )
        pending = (
            set()
            if stage is Stage.TOOL and reads_tool_call
            else {name for name in reads if _still_to_answer(policy, name, stage, answered)}
        )
        kinds = {a.kind for a in acted}
        stops = "block" in kinds or ("restrict_tools" in kinds and "mask" not in kinds)
        if pending and not (stops and rule.when.matches(answers, {*errored, *pending}) is True):
            continue
        decided = rule.when.matches(answers, errored)
        if decided:
            matched.append(Matched(rule, stage, acted))
        elif fail_closed and decided is None:
            kept = [a for a in acted if a.kind in FAIL_CLOSED_ACTIONS]
            if kept:
                matched.append(Matched(rule, stage, kept, failed=True))
    return matched


def errored_lenses(answered: list[Answered]) -> set[str]:
    return {o.lens.name for o in answered if o.errored}


@dataclass
class TurnState:
    """What a stage judges against: the turn's context and what earlier stages found.

    `known` and `errored` are what earlier stages answered and which of those failed; `done`
    names the rules already matched. `keep_answers` takes a stage's answers before its rules
    are matched, so a failed match still keeps them.
    """

    context: TurnContext
    known: Mapping[str, Answer] = field(default_factory=dict)
    errored: AbstractSet[str] = frozenset()
    done: AbstractSet[str] = frozenset()
    keep_answers: Callable[[list[Answered]], None] | None = None


async def judge_stage(
    policy: ResolvedPolicy,
    stage: Stage,
    *,
    lenses: list[Lens],
    turn: TurnState,
    deadline_ms: float | None = None,
    sample: bool = True,
    retry: list[Lens] | None = None,
    act_as: ActAs | None = None,
    fail_closed: bool | None = None,
) -> Verdict:
    """Ask a stage's lenses, then match the policy's rules on what they and earlier stages said.

    A lens answered here replaces what `turn` knew of it. `retry` lenses are asked again
    whatever their sample. `act_as` is how this stage carries out a rule's enforced actions.
    `fail_closed` defaults to the policy's.
    """
    context = turn.context
    answered = await answer_lenses(
        lenses, context, stage, deadline_ms=deadline_ms, sample=sample, policy=policy
    )
    if retry:
        answered += await answer_lenses(
            retry, context, stage, deadline_ms=deadline_ms, sample=False, policy=policy
        )
    if turn.keep_answers is not None:
        turn.keep_answers(answered)
    fresh = {o.lens.name: o.answer for o in answered}
    matched = match_rules(
        policy,
        {**turn.known, **fresh},
        stage,
        done=turn.done,
        errored=(set(turn.errored) - fresh.keys()) | errored_lenses(answered),
        fail_closed=policy.fails_closed if fail_closed is None else fail_closed,
        act_as=act_as,
    )
    return Verdict(answered, matched)
