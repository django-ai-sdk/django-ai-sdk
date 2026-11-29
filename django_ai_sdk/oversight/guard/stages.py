from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from pydantic import ValidationError

from django_ai_sdk.oversight.conf import deadline_ms, setting
from django_ai_sdk.oversight.guard.judging import TurnState, judge_stage
from django_ai_sdk.oversight.guard.notices import (
    TOO_LONG_MESSAGE,
    TOOL_UNAVAILABLE_MESSAGE,
    UNCHECKED_TEXT,
    first_block_message,
    merge_restrict,
    notice_base,
    removed_tool_message,
    restricted_tools,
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
    from django_ai_sdk.oversight.guard.masking import MaskGroup
    from django_ai_sdk.oversight.rules import Action, Rule
    from django_ai_sdk.oversight.types import Answer, ToolCall, TurnContext

MAX_HISTORY_JUDGED = 20
HISTORY_CONCURRENCY = 4


@dataclass
class StageResult:
    stage: Stage = Stage.GATE
    text: str = ""
    changed: bool = False
    blocked: bool = False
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


async def judge_question(guard: TurnGuard) -> StageResult:
    result = StageResult(Stage.GATE, text=guard.context.input)
    if not guard.active:
        return result
    if guard.policy_unloaded:
        return _block_question(guard, result, str(Block.DEFAULT_MESSAGE))
    limit = setting("MAX_INPUT_CHARS")
    if limit and len(guard.context.input) > limit:
        guard.too_long = True
        return _block_question(guard, result, str(TOO_LONG_MESSAGE))
    try:
        matched = await _judge_turn_text(guard, Stage.GATE, {Subject.QUESTION})
        guard.matched.extend(matched)
        masks = _mask_or_block(guard, matched, Subject.QUESTION)
        block = first_block_message(matched)
        guard.restrict = restricted_tools(matched, guard.restrict)
        if block is not None:
            result.block(block)
        if masks:
            masked = mask_all(guard.context.input, masks)
            result.changed = masked != guard.context.input
            guard.context.input = masked
        result.text = guard.context.input
        result.notice = guard.notices.stage_notice(
            Stage.GATE, matched, result.blocked, result.message
        )
        return result
    except Exception:
        if guard.record_stage_error("gate failed", block_turn=True):
            return _block_question(guard, result, str(Block.DEFAULT_MESSAGE))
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
        fail_closed=guard.fails_closed,
        known=guard.context.answers,
        errored=guard.errored_lenses(),
        done=done,
        keep_answers=guard.keep_answers,
    )


def _mask_or_block(guard: TurnGuard, matched: list[Matched], subject: Subject) -> list[MaskGroup]:
    """The masks to apply; a mask that cannot say where becomes a block."""
    groups, unpointed = guard.masks.find_masks(matched, subject)
    for match, mask in unpointed:
        match.acted = [Block(mask.message) if a is mask else a for a in match.acted]
    return groups


def _block_instead_of_mask(rule: Rule, acted: list[Action]) -> list[Action]:
    """A tool call's arguments are never masked: a mask on its rule blocks the call."""
    mask = next((a for a in rule.then if isinstance(a, Mask)), None)
    if mask is not None and not any(a.kind == "block" for a in acted):
        return [*acted, Block(mask.message)]
    return acted


def _block_question(guard: TurnGuard, result: StageResult, message: str) -> StageResult:
    result.block(message)
    result.notice = {**notice_base(guard.id, Stage.GATE, Outcome.BLOCKED), "message": message}
    return result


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
        return _block_question(guard, result, str(Block.DEFAULT_MESSAGE))
    lenses = guard.resolved.active_lenses(Stage.GATE, Subject.QUESTION)
    items = _history_items(earlier, question, history=history) if lenses else []
    if not items:
        return result
    unread, items = items[:-MAX_HISTORY_JUDGED], items[-MAX_HISTORY_JUDGED:]
    limit = setting("MAX_INPUT_CHARS")
    if limit and len(guard.context.input) + sum(len(get()) for get, _ in items) > limit:
        guard.too_long = True
        return _block_question(guard, result, str(TOO_LONG_MESSAGE))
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
            return _block_question(guard, result, str(Block.DEFAULT_MESSAGE))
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
        result.notice = guard.notices.stage_notice(Stage.GATE, recorded, True, result.message)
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
        masks = _mask_or_block(guard, matched, Subject.ANSWER)
        block = first_block_message(matched)
        if block is not None:
            result.block(block)
            result.changed = True
            result.text = block
        elif masks:
            masked = mask_all(result.text, masks)
            result.changed = masked != result.text
            result.text = masked
        if result.changed:
            guard.context.output = result.text
        result.notice = guard.notices.stage_notice(
            Stage.FINISH, matched, result.blocked, result.message, result
        )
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
    result.block(str(Block.DEFAULT_MESSAGE))
    result.changed = True
    result.text = guard.context.output = result.message
    return result
