from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from pydantic import ValidationError

from django_ai_sdk.logger import get_logger
from django_ai_sdk.oversight.conf import deadline_ms, setting
from django_ai_sdk.oversight.guard.judging import TurnState, judge_stage
from django_ai_sdk.oversight.guard.notices import (
    TOO_LONG_MESSAGE,
    TOOL_UNAVAILABLE_MESSAGE,
    UNCHECKED_TEXT,
    blocks_unchecked,
    first_block_message,
    merge_restrict,
    notice_base,
    removed_tool_message,
    restricted_tools,
    unchecked_message,
)
from django_ai_sdk.oversight.patterns import mask_all
from django_ai_sdk.oversight.rules import Block, Mask, RestrictTools
from django_ai_sdk.oversight.types import Outcome, Stage, Subject

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Set as AbstractSet

    from pydantic import BaseModel

    from django_ai_sdk.common import ChatMessage
    from django_ai_sdk.oversight.guard import TurnGuard
    from django_ai_sdk.oversight.guard.judging import Answered, Matched
    from django_ai_sdk.oversight.rules import Action, Rule
    from django_ai_sdk.oversight.types import Answer, ToolCall, TurnContext

logger = get_logger(__name__)

MAX_HISTORY_JUDGED = 20
HISTORY_CONCURRENCY = 4


@dataclass
class StageResult:
    stage: Stage = Stage.GATE
    text: str = ""
    changed: bool = False
    blocked: bool = False
    # Blocked only because oversight could not check: a judge failed, or the stage did.
    unchecked: bool = False
    message: str = ""
    notice: dict[str, Any] | None = None
    restrict: list[str] | None = None
    answered: list[Answered] = field(default_factory=list)
    matched: list[Matched] = field(default_factory=list)
    tool: str = ""

    @property
    def answers(self) -> dict[str, Answer]:
        return {o.lens.name: o.answer for o in self.answered}

    @property
    def rules(self) -> list[str]:
        """Rules that matched at this stage, whether they acted or not."""
        return [m.rule.name for m in self.matched]

    def block(self, message: str) -> StageResult:
        self.blocked = True
        self.message = message
        return self

    def block_unchecked(self) -> StageResult:
        """Block because oversight could not check, saying so rather than naming a rule."""
        self.unchecked = True
        return self.block(unchecked_message())


async def judge_question(guard: TurnGuard) -> StageResult:
    result = StageResult(Stage.GATE, text=guard.context.input)
    if not guard.active:
        return result
    if guard.policy_unloaded:
        return _block_question(guard, result.block_unchecked())
    limit = setting("MAX_INPUT_CHARS")
    if limit and len(guard.context.input) > limit:
        guard.too_long = True
        return _block_question(guard, result.block(str(TOO_LONG_MESSAGE)))
    try:
        matched = await _judge_turn_text(guard, Stage.GATE, {Subject.QUESTION})
        guard.matched.extend(matched)
        masks = guard.masks.mask_or_block(matched, Subject.QUESTION)
        block = first_block_message(matched)
        guard.restrict = restricted_tools(matched, guard.restrict)
        if block is not None:
            _block_on(guard, result, matched, block)
        if masks:
            masked = mask_all(guard.context.input, masks)
            result.changed = masked != guard.context.input
            guard.context.input = masked
        result.text = guard.context.input
        result.notice = guard.notices.stage_notice(Stage.GATE, matched, result)
        return result
    except Exception:
        if guard.record_stage_error("gate failed", block_turn=True):
            return _block_question(guard, result.block_unchecked())
        return result


async def _judge_turn_text(guard: TurnGuard, stage: Stage, subjects: set[Subject]) -> list[Matched]:
    verdict = await judge_stage(
        guard.resolved,
        stage,
        lenses=[lens for lens in guard.resolved.active_lenses(stage) if lens.subject in subjects],
        turn=_turn_state(guard, done={m.rule.name for m in guard.matched if not m.on_other_text}),
        deadline_ms=deadline_ms(stage),
    )
    return verdict.matched


def _turn_state(
    guard: TurnGuard, context: TurnContext | None = None, *, done: AbstractSet[str] = frozenset()
) -> TurnState:
    return TurnState(
        context=context or guard.context,
        known=guard.context.answers,
        errored=guard.errored_lenses(),
        done=done,
        keep_answers=guard.keep_answers,
    )


def _block_instead_of_mask(rule: Rule, acted: list[Action]) -> list[Action]:
    """A tool call's arguments are never masked: a mask on its rule blocks the call."""
    mask = next((a for a in rule.then if isinstance(a, Mask)), None)
    if mask is not None and not any(isinstance(a, Block) for a in acted):
        return [*acted, Block(mask.message)]
    return acted


def _block_question(guard: TurnGuard, result: StageResult) -> StageResult:
    result.notice = notice_base(guard.id, Stage.GATE, Outcome.BLOCKED)
    result.notice["message"] = result.message
    if result.unchecked:
        result.notice["unchecked"] = True
    return result


def _block_on(guard: TurnGuard, result: StageResult, matched: list[Matched], message: str) -> None:
    """Block with `message`; a block only failed matches made says oversight could not check."""
    if blocks_unchecked(matched):
        result.block_unchecked()
        warn_unchecked(guard, result.stage, matched)
    else:
        result.block(message)


def warn_unchecked(guard: TurnGuard, stage: Stage, matched: list[Matched]) -> None:
    """Log a block that only failed matches made, with what the lenses they read failed on."""
    failed = [m for m in matched if m.failed and m.acted]
    read = {name for m in failed for name in m.rule.lenses()}
    errors: dict[str, str] = {}
    for item in guard.answered:
        if item.lens.name in read and item.errored:
            errors[item.lens.name] = answer_errors(item.answer)
    logger.warning(
        "Oversight blocked turn %s on %s: policy %s, rule %s could not be checked (%s)",
        guard.id,
        stage,
        guard.resolved.name,
        ", ".join(sorted({m.rule.name for m in failed})),
        "; ".join(f"{lens}: {error}" for lens, error in sorted(errors.items()))
        or "no lens error recorded",
    )


def answer_errors(answer: Answer) -> str:
    """Each error in an answer's trail and its own, with the judge that hit it."""
    tried = [*answer.trail, answer]
    return ", ".join(" ".join(filter(None, (a.answerer, a.error))) for a in tried if a.error)


async def judge_history(
    guard: TurnGuard,
    earlier: list[ChatMessage],
    question: ChatMessage | None = None,
    *,
    history: bool = True,
) -> StageResult:
    result = StageResult(Stage.GATE, text=guard.context.input)
    if not guard.active:
        return result
    guard.set_history(earlier)
    if guard.policy_unloaded:
        return _block_question(guard, result.block_unchecked())
    lenses = guard.resolved.active_lenses(Stage.GATE, Subject.QUESTION)
    items = _history_items(earlier, question, history=history) if lenses else []
    if not items:
        return result
    unread, items = items[:-MAX_HISTORY_JUDGED], items[-MAX_HISTORY_JUDGED:]
    limit = setting("MAX_INPUT_CHARS")
    if limit and len(guard.context.input) + sum(len(get()) for get, _ in items) > limit:
        guard.too_long = True
        return _block_question(guard, result.block(str(TOO_LONG_MESSAGE)))
    if unread and guard.fails_closed:
        for _get, put in unread:
            put(str(UNCHECKED_TEXT))
    elif unread:
        guard.note_error("history passed unchecked")
    slots = asyncio.Semaphore(HISTORY_CONCURRENCY)

    async def judge(text: str) -> StageResult:
        async with slots:
            return await guard.masks.mask_other_text(lenses, text, Stage.GATE)

    try:
        judged = await asyncio.gather(*(judge(get()) for get, _ in items))
    except Exception:
        if guard.record_stage_error("history check failed", block_turn=True):
            return _block_question(guard, result.block_unchecked())
        return result
    found: list[Matched] = []
    for (_read, put), one in zip(items, judged, strict=True):
        put(one.text)
        found.extend(one.matched)
        if one.blocked and not result.blocked:
            result.block(one.message)
        if one.restrict is not None:
            guard.restrict = merge_restrict(guard.restrict, one.restrict)
    recorded = guard.record_other_text_findings(
        Stage.GATE, [o for one in judged for o in one.answered], found
    )
    guard.set_history(earlier)
    if result.blocked:
        if blocks_unchecked(found):
            result.block_unchecked()
            warn_unchecked(guard, Stage.GATE, found)
        result.notice = guard.notices.stage_notice(Stage.GATE, recorded, result)
        await guard.write_ahead()
    return result


def _history_items(
    earlier: list[ChatMessage], question: ChatMessage | None, *, history: bool
) -> list[tuple[Callable[[], str], Callable[[str], None]]]:
    items: list[tuple[Callable[[], str], Callable[[str], None]]] = []
    for message in [*earlier, question] if question else earlier:
        said = message.role in {"user", "assistant"} and message.content
        if history and said and message is not question:
            items.append(
                (
                    lambda m=message: m.content,
                    lambda text, m=message: setattr(m, "content", text),
                )
            )
        for attachment in message.attachments:
            if attachment.context:
                items.append(
                    (
                        lambda a=attachment: a.context,
                        lambda text, a=attachment: setattr(a, "context", text),
                    )
                )
    return items


async def judge_tool_call(guard: TurnGuard, call: ToolCall) -> str | None:
    if not guard.active:
        return None
    if guard.policy_unloaded:
        return str(Block.DEFAULT_MESSAGE)
    try:
        key = f"{call.name}:{json.dumps(call.arguments, sort_keys=True, default=str)}"
        if key in guard.blocked_calls:
            return guard.blocked_calls[key]
        if not guard.allows_tool(call.name):
            return str(TOOL_UNAVAILABLE_MESSAGE)
        lenses = guard.resolved.active_lenses(Stage.TOOL, Subject.TOOL_CALL)
        if not lenses:
            return None
        verdict = await judge_stage(
            guard.resolved,
            Stage.TOOL,
            lenses=lenses,
            turn=_turn_state(guard, guard.context.model_copy(update={"tool_call": call})),
            deadline_ms=deadline_ms(Stage.TOOL),
            act_as=_block_instead_of_mask,
        )
        tool_lenses = {lens.name for lens in lenses}
        matched = [m for m in verdict.matched if m.rule.lenses() & tool_lenses]
        recorded = {m.rule.name for m in guard.matched if not m.on_other_text}
        guard.matched.extend(m for m in matched if m.rule.name not in recorded)
        block = first_block_message(matched)
        guard.restrict = restricted_tools(matched, guard.restrict)
        if block is not None:
            if blocks_unchecked(matched):
                warn_unchecked(guard, Stage.TOOL, matched)
            guard.blocked_calls[key] = block
            return block
        if not guard.allows_tool(call.name):
            restricting = next(
                ((m, a) for m in matched for a in m.acted if isinstance(a, RestrictTools)),
                None,
            )
            return (
                removed_tool_message(*restricting) if restricting else str(TOOL_UNAVAILABLE_MESSAGE)
            )
        return None
    except Exception:
        fails_closed = guard.record_stage_error("tool check failed", block_turn=False)
        return str(Block.DEFAULT_MESSAGE) if fails_closed else None


async def judge_answer(guard: TurnGuard, output: str | None) -> StageResult:
    if output is not None:
        guard.context.output = output
    guard.original_output = guard.original_output or guard.context.output
    result = StageResult(Stage.FINISH, text=guard.context.output)
    if not guard.active:
        return result
    if guard.policy_unloaded:
        return _withhold_answer(guard, result)
    try:
        matched = await _judge_turn_text(
            guard, Stage.FINISH, {Subject.ANSWER, Subject.EXCHANGE, Subject.SOURCES}
        )
        guard.matched.extend(matched)
        masks = guard.masks.mask_or_block(matched, Subject.ANSWER)
        block = first_block_message(matched)
        if block is not None:
            _block_on(guard, result, matched, block)
            result.changed = True
            result.text = result.message
        elif masks:
            masked = mask_all(result.text, masks)
            result.changed = masked != result.text
            result.text = masked
        if result.changed:
            guard.context.output = result.text
        result.notice = guard.notices.stage_notice(Stage.FINISH, matched, result)
        return result
    except Exception:
        if guard.record_stage_error("finish failed", block_turn=True):
            return _withhold_answer(guard, result)
        return result


def withhold_unfit(guard: TurnGuard, finished: StageResult, schema: type[BaseModel]) -> None:
    if not finished.changed or finished.blocked:
        return
    try:
        schema.model_validate_json(finished.text)
    except ValidationError:
        guard.block("masked result does not fit its schema")
        finished.blocked = True
        finished.message = finished.text = str(Block.DEFAULT_MESSAGE)


def _withhold_answer(guard: TurnGuard, result: StageResult) -> StageResult:
    result.block_unchecked()
    result.changed = True
    result.text = guard.context.output = result.message
    return result
