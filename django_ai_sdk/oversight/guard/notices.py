from __future__ import annotations

from typing import TYPE_CHECKING, Any

from django.utils.translation import gettext_lazy as _

from django_ai_sdk.errors import ErrorCode, get_error_spec
from django_ai_sdk.oversight.conf import setting
from django_ai_sdk.oversight.content import stored_value
from django_ai_sdk.oversight.rules import (
    ACTION_ORDER,
    TOOL_UNAVAILABLE_MESSAGE,
    USER_FACING,
    Block,
    Mask,
    RestrictTools,
)
from django_ai_sdk.oversight.types import Outcome, Stage, worst_outcome

if TYPE_CHECKING:
    from collections.abc import Iterable

    from django_ai_sdk.oversight.guard import TurnGuard
    from django_ai_sdk.oversight.guard.judging import Matched
    from django_ai_sdk.oversight.guard.stages import StageResult
    from django_ai_sdk.oversight.rules import Action

TOO_LONG_MESSAGE = _("This message is too long to check. Shorten it and try again.")
UNCHECKED_TEXT = _("[withheld: could not be checked]")
BLOCKED_TEXT = _("[withheld: blocked by oversight]")


def notice_base(turn_id: Any, stage: Stage, outcome: Outcome) -> dict[str, Any]:
    return {"turn_id": str(turn_id), "stage": str(stage), "outcome": str(outcome)}


def rule_notes(matched: list[Matched], told: set[str]) -> list[dict[str, Any]]:
    notes: list[dict[str, Any]] = []
    for match in matched:
        rule = match.rule
        if not match.acted or not rule.notice or match.failed or rule.name in told:
            continue
        told.add(rule.name)
        acted = {a.kind for a in match.acted}
        kinds = [k for k in ACTION_ORDER if k in USER_FACING and k in acted]
        notes.append(
            {
                "kind": kinds[0] if kinds else "notice",
                "also": kinds[1:],
                "text": str(rule.notice),
                "stage": str(match.stage),
            }
        )
    return notes


class TurnNotices:
    def __init__(self, guard: TurnGuard) -> None:
        self.guard = guard
        self.pending: list[dict[str, Any]] = []
        self.told: set[str] = set()

    def stage_notice(
        self, stage: Stage, matched: list[Matched], result: StageResult
    ) -> dict[str, Any] | None:
        """`unchecked` says a block came only from checks that could not run."""
        acted = [m for m in matched if m.acted]
        level = setting("CLIENT_DETAIL")
        detail = level == "full"
        notes = rule_notes([*acted, *self._tool_matches(stage, matched)], self.told)
        shown = [
            m
            for m in acted
            if detail
            or (m.rule.notice and not m.failed)
            or any(a.kind in USER_FACING for a in m.acted)
        ]
        if not shown and not detail and not notes:
            return None
        notice = notice_base(self.guard.id, stage, worst_outcome(*(m.outcome() for m in shown)))
        if notes:
            notice["notes"] = notes
        if result.blocked:
            notice["message"] = result.message
        if result.unchecked:
            notice["unchecked"] = True
        if stage is Stage.FINISH and result.changed:
            notice["replace"] = result.text
        masked = any(isinstance(a, Mask) for m in acted for a in m.acted)
        if stage is Stage.GATE and masked and not result.blocked:
            notice["input"] = self.guard.context.input
        if detail:
            notice["rules"] = [m.rule.name for m in acted]
            notice["detail"] = self._detail(stage, matched)
        return notice

    def _detail(self, stage: Stage, matched: list[Matched]) -> dict[str, Any]:
        policy = self.guard.resolved
        matches = [*matched, *self._tool_matches(stage, matched)]
        return {
            "policy": policy.name,
            "report_outcome": str(worst_outcome(*(m.outcome(report=True) for m in matches))),
            "pending": sorted(lens.name for lens in policy.active_lenses(Stage.REFLECT))
            if stage is Stage.FINISH
            else [],
            "answers": [
                {
                    "lens": o.lens.name,
                    "label": o.lens.display_name,
                    "kind": o.lens.answer.kind,
                    "value": stored_value(o.lens, o.answer),
                    "confidence": o.answer.confidence if o.answer.ok else None,
                    "answerer": o.answer.answerer,
                    "model": o.answer.model,
                    "error": o.answer.error,
                    "latency_ms": o.answer.latency_ms,
                }
                for o in self.guard.answered
                if o.stage is stage
            ],
            "matches": [
                {
                    "rule": m.rule.name,
                    "mode": str(m.rule.mode),
                    "failed": m.failed,
                    "acted": [a.kind for a in m.acted],
                    "would": [a.kind for a in m.rule.then],
                    "notice": str(m.rule.notice),
                }
                for m in matches
            ],
        }

    def _tool_matches(self, stage: Stage, matched: list[Matched]) -> list[Matched]:
        if stage is not Stage.FINISH:
            return []
        return [m for m in self.guard.matched if m.stage is Stage.TOOL and m not in matched]


def first_block_message(matched: Iterable[Matched]) -> str | None:
    """The first matched block's message; a match on what was checked goes before a failed one."""
    blocks = [(m, a) for m in matched for a in m.acted if isinstance(a, Block)]
    if not blocks:
        return None
    return block_message(*next(((m, a) for m, a in blocks if not m.failed), blocks[0]))


def blocks_unchecked(matched: Iterable[Matched]) -> bool:
    """True when the matches that block all failed: oversight could not check, it found nothing.

    A match blocks with a Block, or a RestrictTools that takes every tool away.
    """
    blocking = [m for m in matched if any(_blocks(a) for a in m.acted)]
    return bool(blocking) and all(m.failed for m in blocking)


def _blocks(action: Action) -> bool:
    return isinstance(action, Block) or (isinstance(action, RestrictTools) and not action.names)


def unchecked_message() -> str:
    """What a person sees when a block comes only from checks that could not run."""
    return str(get_error_spec(ErrorCode.OVERSIGHT_UNAVAILABLE).message)


def restricted_tools(matched: Iterable[Matched], restrict: list[str] | None) -> list[str] | None:
    for match in matched:
        for action in match.acted:
            if isinstance(action, RestrictTools):
                restrict = merge_restrict(restrict, action.names)
    return restrict


def merge_restrict(restrict: list[str] | None, names: list[str]) -> list[str]:
    if not names or restrict == []:
        return []
    return sorted({*(restrict or []), *names})


def block_message(match: Matched, block: Block) -> str:
    """A failed match says the checks are unavailable, never the rule's own text."""
    if match.failed:
        return unchecked_message()
    return block.shown


def removed_tool_message(match: Matched, restrict: RestrictTools) -> str:
    if match.failed:
        return str(TOOL_UNAVAILABLE_MESSAGE)
    return restrict.shown
