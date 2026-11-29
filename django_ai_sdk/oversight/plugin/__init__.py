from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from django_ai_sdk.adapters.run import user_content
from django_ai_sdk.common import last_user_message
from django_ai_sdk.oversight.agents import (
    ChosenPolicy,
    choose_policy,
    named_policy,
    overrides_get_oversight,
)
from django_ai_sdk.oversight.conf import is_enabled
from django_ai_sdk.oversight.guard import (
    current_guard,
    guard_turn,
    joins_turn,
    settled_outside_a_turn,
)
from django_ai_sdk.oversight.guard.notices import UNCHECKED_TEXT
from django_ai_sdk.oversight.plugin.hooks import (
    GateQuestionHook,
    JudgeAnswerHook,
    JudgeToolCallHook,
    LimitToolChoiceHook,
    MaskToolResultHook,
    OversightHook,
    RecordUsageHook,
    StopClosedTurnHook,
    question_index,
    said_text,
)
from django_ai_sdk.oversight.plugin.hooks import (
    mask_streamed_result as mask_streamed_result,
)
from django_ai_sdk.oversight.plugin.request import TurnRequest

if TYPE_CHECKING:
    from django_ai_sdk.common import ChatMessage

UNNAMED_AGENT = SimpleNamespace(name="Haystack agent", oversight=None)


def policy_agent(turn: TurnRequest) -> Any:
    if turn.agent is None and current_guard() is None:
        return UNNAMED_AGENT
    return turn.agent


def needs_own_turn_sync(turn: TurnRequest) -> bool:
    """Whether the run needs a turn of its own, which only an async run opens. It reuses the
    policy already chosen for the turn; without one it reads the declared policy, and when
    only get_oversight() could tell, it answers True.
    """
    if not _may_open_turn(turn):
        return False
    agent, oversight = policy_agent(turn), turn.oversight
    if turn.chosen_policy is not None:
        return _needs_own_turn_under(turn.chosen_policy)
    try:
        if oversight is None and overrides_get_oversight(agent):
            return True
        if oversight is None:
            name = named_policy(getattr(agent, "oversight", None), "Agent.oversight")
        else:
            name = named_policy(oversight, "oversight=")
    except Exception:
        return True
    return bool(name) and not joins_turn(current_guard(), name)


async def needs_own_turn(turn: TurnRequest) -> bool:
    """True also when the policy cannot be determined."""
    if not _may_open_turn(turn):
        return False
    return _needs_own_turn_under(await choose_turn_policy(turn))


def _may_open_turn(turn: TurnRequest) -> bool:
    return policy_agent(turn) is not None and turn.oversight is not False and is_enabled()


def _needs_own_turn_under(chosen: ChosenPolicy) -> bool:
    if chosen.error and not chosen.name:
        return True
    return bool(chosen.name) and not joins_turn(current_guard(), chosen.name)


async def choose_turn_policy(turn: TurnRequest) -> ChosenPolicy:
    """Choose the turn's policy once; the turn the run opens keeps this choice."""
    if turn.chosen_policy is None:
        turn.chosen_policy = await choose_policy(
            policy_agent(turn), channel=turn.channel, user=turn.user, oversight=turn.oversight
        )
    return turn.chosen_policy


def build_oversight_hooks() -> dict[str, list[Any]]:
    return {
        "before_run": [GateQuestionHook()],
        "before_llm": [StopClosedTurnHook(), LimitToolChoiceHook()],
        "before_tool": [JudgeToolCallHook()],
        "after_tool": [MaskToolResultHook()],
        "after_run": [RecordUsageHook(), JudgeAnswerHook()],
    }


def _merge_oversight_hooks(hooks: dict[str, list[Any]] | None) -> dict[str, list[Any]]:
    """Merge the oversight hooks into `hooks`, once, where each must run."""
    merged = {
        point: [h for h in items if not isinstance(h, OversightHook)]
        for point, items in (hooks or {}).items()
    }
    for point, ours in build_oversight_hooks().items():
        others = merged.get(point, [])
        merged[point] = [*others, *ours] if point == "after_run" else [*ours, *others]
    return merged


async def run_with_oversight(
    agent: Any,
    messages: list[Any],
    *,
    turn: TurnRequest | None = None,
    hook_context: dict[str, Any] | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Run a Haystack Agent with oversight. Read what it decided on `turn` afterwards."""
    turn = turn or TurnRequest()
    kwargs["hook_context"] = turn.hook_context(**(hook_context or {}))
    agent = _apply_oversight(agent)
    asked = question_index(messages)
    async with guard_turn(
        policy_agent(turn),
        channel=turn.channel,
        user=turn.user,
        thread_id=turn.thread_id,
        input=said_text(messages[asked]) if asked is not None else "",
        oversight=turn.oversight,
        chosen=turn.chosen_policy,
        keep_open=turn.keep_open,
    ) as guard:
        if guard is not None:
            guard.message_id = turn.message_id or guard.message_id
            guard.on_tool_results = turn.on_tool_results
        turn.guard = guard
        return await agent.run_async(messages=messages, **kwargs)


def run_with_oversight_sync(
    agent: Any, messages: list[Any], *, turn: TurnRequest, **kwargs: Any
) -> dict[str, Any]:
    """Inside a turn its tool calls are blocked (the guard is async only). A run that
    needs its own turn raises RuntimeError.
    """
    if needs_own_turn_sync(turn):
        raise RuntimeError("This run needs a turn of its own: use run_with_oversight.")
    return run_without_own_turn_sync(agent, messages, turn=turn, **kwargs)


def run_without_own_turn_sync(
    agent: Any, messages: list[Any], *, turn: TurnRequest, **kwargs: Any
) -> dict[str, Any]:
    """For a caller that already asked needs_own_turn_sync(turn) and got False."""
    with settled_outside_a_turn():
        return _apply_oversight(agent).run(
            messages=messages, hook_context=turn.hook_context(), **kwargs
        )


def _apply_oversight(agent: Any) -> Any:
    return agent.clone(hooks=_merge_oversight_hooks(agent.hooks))


def mask_stored_question(messages: list[ChatMessage], turn: TurnRequest) -> None:
    gate = turn.gate_result
    if gate is not None and gate.changed and (question := last_user_message(messages)):
        content = user_content(question, gate.text)
        question.content = content if content is not None else str(UNCHECKED_TEXT)
